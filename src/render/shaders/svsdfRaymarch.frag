// Custom WebGL2 (GLSL ES 3.00) 3D Sphere Tracing shader for the Implicit
// Swept Volume SDF (SVSDF) of the composite swinging door (Opsi A, Section 4.4-4.5).
//
// Designed for THREE.ShaderMaterial({ glslVersion: THREE.GLSL3, side: THREE.BackSide }).
// Three.js prepends `#version 300 es`, precision qualifiers, `viewMatrix`, `cameraPosition`,
// `isOrthographic`, and color/tone-mapping helpers.
// Coordinate convention: right-handed 3D (+X right, +Y up, +Z toward viewer).
// Door hinge sits at uHingePos = (-0.5, 0, 0); +theta rotates +X toward -Z (Ry(theta)).

in vec3 vWorldPos;

layout(location = 0) out vec4 fragColor;

// Swept angle interval [thetaMin, thetaMax] in radians
uniform float uThetaMin;
uniform float uThetaMax;

// Composite door geometry (matches DEFAULT_DOOR_CONFIG in src/core/geometry/compositeDoorSdf.ts)
uniform vec3  uHingePos;         // (-0.5, 0.0, 0.0)
uniform vec3  uDoorHalfExtents;  // (0.50, 1.10, 0.04) -> W=1.0, H=2.2, T=0.08
uniform float uCornerRadius;     // rho in {0.0, 0.01, 0.03}
uniform float uSmoothMinK;       // k = 0.02
uniform float uHandleLength;     // 0.14
uniform float uHandleRadius;     // 0.02
uniform float uHandlePosXRatio;  // 0.88
uniform float uHandlePosY;       // 1.02
uniform float uHandleOffsetZ;    // 0.07
uniform float uHingeRadius;      // 0.045

// Proxy bounding box AABB in world space (encloses full swept volume)
uniform vec3  uBoxMin;
uniform vec3  uBoxMax;

// Camera projection support (handles both Perspective and Server Top-Down Orthographic)
uniform float uIsOrtho;          // 0.0 = perspective, 1.0 = orthographic
uniform vec3  uCamForward;       // world-space normalized camera look direction

// Visualization controls & live penetration heatmap
uniform float uOpacity;          // base holographic opacity [0..1]
uniform float uShowHeatmap;      // 0.0 or 1.0
uniform float uHasContact;       // 0.0 or 1.0
uniform vec3  uContactPos;       // world-space contact point
uniform float uPenetrationDepth; // meters
uniform vec3  uPlayerPos0;       // P1 root position (for proximity heat glow)
uniform vec3  uPlayerPos1;       // P2 root position
uniform float uTime;             // animation clock (seconds)

const int   MAX_STEPS  = 96;
const float HIT_EPS    = 0.0015;
const float INV_PHI    = 0.61803398875;
const float EPS_STATIC = 1e-6;

// ---------------------------------------------------------------------------
// Exact Composite Door SDF (parity with src/core/geometry/compositeDoorSdf.ts)
// ---------------------------------------------------------------------------

float sdRoundedBox(vec3 p, vec3 b, float r) {
  vec3 q = abs(p) - (b - vec3(r));
  return length(max(q, 0.0)) + min(max(q.x, max(q.y, q.z)), 0.0) - r;
}

float sdCapsule(vec3 p, vec3 a, vec3 b, float r) {
  vec3 pa = p - a;
  vec3 ba = b - a;
  float baLenSq = dot(ba, ba);
  float h = baLenSq > 1e-12 ? clamp(dot(pa, ba) / baLenSq, 0.0, 1.0) : 0.0;
  return length(pa - ba * h) - r;
}

float sminPoly(float a, float b, float k) {
  if (k <= 0.0) return min(a, b);
  float h = max(k - abs(a - b), 0.0);
  return min(a, b) - (h * h) / (4.0 * k);
}

// Inverse of Ry(theta): Ry(-theta) * (p - uHingePos)
vec3 worldToHingeLocal(vec3 p, float theta) {
  vec3 rel = p - uHingePos;
  float c = cos(theta);
  float s = sin(theta);
  return vec3(c * rel.x - s * rel.z, rel.y, s * rel.x + c * rel.z);
}

float evalCompositeDoorSdfLocal(vec3 pLocal) {
  // 1. Door leaf centered at (W/2, H/2, 0) in hinge-local frame
  vec3 pLeaf = pLocal - vec3(uDoorHalfExtents.x, uDoorHalfExtents.y, 0.0);
  float fLeaf = sdRoundedBox(pLeaf, uDoorHalfExtents, uCornerRadius);

  // 2. Front & back lever handles
  float width = 2.0 * uDoorHalfExtents.x;
  float height = 2.0 * uDoorHalfExtents.y;
  float hxEnd = uHandlePosXRatio * width;
  float hxStart = hxEnd - uHandleLength;
  float hy = uHandlePosY;
  float hz = uHandleOffsetZ;

  float fH1 = sdCapsule(pLocal, vec3(hxStart, hy, hz),  vec3(hxEnd, hy, hz),  uHandleRadius);
  float fH2 = sdCapsule(pLocal, vec3(hxStart, hy, -hz), vec3(hxEnd, hy, -hz), uHandleRadius);

  // 3. Cylindrical hinge post along x = 0, z = 0
  float fHinge = sdCapsule(
    pLocal,
    vec3(0.0, uHingeRadius, 0.0),
    vec3(0.0, height - uHingeRadius, 0.0),
    uHingeRadius
  );

  float fAttachments = min(min(fH1, fH2), fHinge);
  return sminPoly(fLeaf, fAttachments, uSmoothMinK);
}

float evalCompositeDoorSdfWorld(vec3 pWorld, float theta) {
  return evalCompositeDoorSdfLocal(worldToHingeLocal(pWorld, theta));
}

// ---------------------------------------------------------------------------
// Conservative Swept SDF + Analytical Interior SVSDF (parity with implicitSvsdf.ts)
// ---------------------------------------------------------------------------

float evalConservativeSweptSdf(vec3 pWorld, float thMin, float thMax) {
  float span = thMax - thMin;
  if (span <= EPS_STATIC) {
    return evalCompositeDoorSdfWorld(pWorld, thMin);
  }

  vec2 relXZ = vec2(pWorld.x - uHingePos.x, pWorld.z - uHingePos.z);
  float rCyl = length(relXZ);
  float phi = rCyl > 1e-6 ? atan(-relXZ.y, relXZ.x) : thMin;
  float thetaClamped = clamp(phi, thMin, thMax);

  float thickness = 2.0 * uDoorHalfExtents.z;
  float halfWindow = rCyl > 1e-4
    ? min(span * 0.5, atan(thickness + uHandleOffsetZ, rCyl) + 0.15)
    : span * 0.5;

  float lo = max(thMin, thetaClamped - halfWindow);
  float hi = min(thMax, thetaClamped + halfWindow);

  float t1 = hi - INV_PHI * (hi - lo);
  float t2 = lo + INV_PHI * (hi - lo);
  float f1 = evalCompositeDoorSdfWorld(pWorld, t1);
  float f2 = evalCompositeDoorSdfWorld(pWorld, t2);

  for (int i = 0; i < 5; i++) {
    if (f1 < f2) {
      hi = t2;
      t2 = t1;
      f2 = f1;
      t1 = hi - INV_PHI * (hi - lo);
      f1 = evalCompositeDoorSdfWorld(pWorld, t1);
    } else {
      lo = t1;
      t1 = t2;
      f1 = f2;
      t2 = lo + INV_PHI * (hi - lo);
      f2 = evalCompositeDoorSdfWorld(pWorld, t2);
    }
  }

  float bestVal = evalCompositeDoorSdfWorld(pWorld, 0.5 * (lo + hi));
  bestVal = min(bestVal, evalCompositeDoorSdfWorld(pWorld, thetaClamped));
  bestVal = min(bestVal, evalCompositeDoorSdfWorld(pWorld, thMin));
  bestVal = min(bestVal, evalCompositeDoorSdfWorld(pWorld, thMax));
  return bestVal;
}

float evalImplicitSvsdf(vec3 pWorld, float thMin, float thMax) {
  float gSweep = evalConservativeSweptSdf(pWorld, thMin, thMax);
  if (gSweep >= 0.0 || (thMax - thMin) <= EPS_STATIC) {
    return gSweep;
  }

  vec2 relXZ = vec2(pWorld.x - uHingePos.x, pWorld.z - uHingePos.z);
  float rCyl = length(relXZ);
  float width = 2.0 * uDoorHalfExtents.x;
  float height = 2.0 * uDoorHalfExtents.y;
  float halfT = uDoorHalfExtents.z;

  float dArc = min(max(0.0, width - rCyl), rCyl + uHingeRadius);

  vec3 pLocalMin = worldToHingeLocal(pWorld, thMin);
  vec3 pLocalMax = worldToHingeLocal(pWorld, thMax);
  float dCaps = min(max(0.0, halfT - pLocalMin.z), max(0.0, pLocalMax.z + halfT));
  float dVert = max(0.0, min(pWorld.y, height - pWorld.y));

  float exactInterior = -min(min(dArc, dCaps), dVert);
  return min(exactInterior, gSweep);
}

vec3 calcSvsdfNormal(vec3 p, float thMin, float thMax, vec3 fallbackN) {
  const float h = 0.002;
  const vec2 k = vec2(1.0, -1.0);
  vec3 g =
    k.xyy * evalImplicitSvsdf(p + k.xyy * h, thMin, thMax) +
    k.yyx * evalImplicitSvsdf(p + k.yyx * h, thMin, thMax) +
    k.yxy * evalImplicitSvsdf(p + k.yxy * h, thMin, thMax) +
    k.xxx * evalImplicitSvsdf(p + k.xxx * h, thMin, thMax);
  float gLen = length(g);
  return gLen > 1e-6 ? g / gLen : fallbackN;
}

// Robust ray-AABB slab intersection with explicit parallel-axis handling
// (avoids sign-flip and float32 edge ULP artifacts for axis-aligned ortho rays).
vec2 intersectAABB(vec3 ro, vec3 rd, vec3 boxMin, vec3 boxMax) {
  float tNear = -1e9;
  float tFar  =  1e9;
  const float pad = 1e-4;

  // X slab
  if (abs(rd.x) < 1e-6) {
    if (ro.x < boxMin.x - pad || ro.x > boxMax.x + pad) return vec2(1.0, -1.0);
  } else {
    float invX = 1.0 / rd.x;
    float tx0 = (boxMin.x - ro.x) * invX;
    float tx1 = (boxMax.x - ro.x) * invX;
    tNear = max(tNear, min(tx0, tx1));
    tFar  = min(tFar,  max(tx0, tx1));
  }

  // Y slab
  if (abs(rd.y) < 1e-6) {
    if (ro.y < boxMin.y - pad || ro.y > boxMax.y + pad) return vec2(1.0, -1.0);
  } else {
    float invY = 1.0 / rd.y;
    float ty0 = (boxMin.y - ro.y) * invY;
    float ty1 = (boxMax.y - ro.y) * invY;
    tNear = max(tNear, min(ty0, ty1));
    tFar  = min(tFar,  max(ty0, ty1));
  }

  // Z slab
  if (abs(rd.z) < 1e-6) {
    if (ro.z < boxMin.z - pad || ro.z > boxMax.z + pad) return vec2(1.0, -1.0);
  } else {
    float invZ = 1.0 / rd.z;
    float tz0 = (boxMin.z - ro.z) * invZ;
    float tz1 = (boxMax.z - ro.z) * invZ;
    tNear = max(tNear, min(tz0, tz1));
    tFar  = min(tFar,  max(tz0, tz1));
  }

  return vec2(tNear, tFar);
}

void main() {
  if (uOpacity <= 0.005) discard;

  float thMin = min(uThetaMin, uThetaMax);
  float thMax = max(uThetaMin, uThetaMax);

  // Reconstruct world-space ray for either Perspective or Orthographic camera
  vec3 ro;
  vec3 rd;
  float maxRayDist;

  if (uIsOrtho > 0.5) {
    float fwdLen = length(uCamForward);
    rd = fwdLen > 1e-6 ? uCamForward / fwdLen : vec3(0.0, -1.0, 0.0);
    float dist = dot(vWorldPos - cameraPosition, rd);
    if (dist <= 1e-5) discard;
    ro = vWorldPos - rd * dist;
    maxRayDist = dist;
  } else {
    vec3 toFrag = vWorldPos - cameraPosition;
    maxRayDist = length(toFrag);
    if (maxRayDist <= 1e-5) discard;
    ro = cameraPosition;
    rd = toFrag / maxRayDist;
  }

  vec2 bounds = intersectAABB(ro, rd, uBoxMin, uBoxMax);
  float tStart = max(bounds.x, 0.0);
  float tEnd   = min(bounds.y, maxRayDist);
  if (tStart >= tEnd) discard;

  // Sphere tracing loop (Hart 1996, up to 96 steps; 0.9 relaxation guards golden-section bound)
  float t = tStart;
  bool hit = false;
  bool startedInside = false;

  for (int i = 0; i < MAX_STEPS; i++) {
    vec3 p = ro + rd * t;
    float d = evalImplicitSvsdf(p, thMin, thMax);

    if (i == 0 && d < 0.0) {
      startedInside = true;
      hit = true;
      break;
    }
    if (d < HIT_EPS) {
      hit = true;
      break;
    }

    t += max(d * 0.9, 0.0015);
    if (t > tEnd) break;
  }

  if (!hit) discard;

  vec3 hitPos = ro + rd * t;
  vec3 V = -rd;
  vec3 N = calcSvsdfNormal(hitPos, thMin, thMax, V);

  // Directional key + rim lighting (guarded half-vector avoids NaN when V == -lightDir)
  vec3 lightDir = normalize(vec3(0.55, 0.80, 0.45));
  float ndotl = max(dot(N, lightDir), 0.0);
  float ndotlBack = max(dot(N, -lightDir), 0.0);
  vec3 hSum = lightDir + V;
  float hLen = length(hSum);
  vec3 H = hLen > 1e-5 ? hSum / hLen : N;
  float spec = pow(max(dot(N, H), 0.0), 32.0);
  float fresnel = pow(1.0 - clamp(abs(dot(N, V)), 0.0, 1.0), 2.1);

  // Analytic distance-scaled horizontal contour bands (uniform-control-flow safe: no fwidth after discard)
  float bandPhase = abs(fract(hitPos.y * 5.0 - 0.5) - 0.5);
  float bandWidth = clamp(0.025 + t * 0.007, 0.025, 0.10);
  float contourLine = 1.0 - smoothstep(0.0, bandWidth, bandPhase);

  // Base cyan/teal swept-volume palette
  float isSweeping = smoothstep(0.002, 0.04, thMax - thMin);
  vec3 baseCold = mix(vec3(0.10, 0.55, 0.78), vec3(0.06, 0.78, 0.92), isSweeping);
  vec3 rimColor = vec3(0.45, 0.96, 1.00);

  vec3 color = baseCold * (0.38 + 0.52 * ndotl + 0.18 * ndotlBack)
             + rimColor * (fresnel * 0.65 + spec * 0.30)
             + vec3(0.30, 0.95, 1.00) * contourLine * 0.14;

  // Penetration & proximity heatmap overlay
  float heat = 0.0;
  if (uShowHeatmap > 0.5) {
    if (uHasContact > 0.5) {
      float dContact = length(hitPos - uContactPos);
      float penFactor = clamp(uPenetrationDepth * 14.0 + 0.35, 0.35, 1.0);
      heat = max(heat, (1.0 - smoothstep(0.05, 0.55, dContact)) * penFactor);
    }
    // Proximity warmth against player torso columns (XZ distance)
    float dP0 = length(hitPos.xz - uPlayerPos0.xz);
    float dP1 = length(hitPos.xz - uPlayerPos1.xz);
    float nearPlayer = 1.0 - smoothstep(0.18, 0.45, min(dP0, dP1));
    heat = max(heat, nearPlayer * 0.65);
  }

  vec3 heatColor = mix(vec3(1.0, 0.55, 0.08), vec3(1.0, 0.14, 0.12), heat);
  float pulse = 0.85 + 0.15 * sin(uTime * 8.0);
  color = mix(color, heatColor * pulse + vec3(1.0, 0.85, 0.6) * fresnel * 0.4, clamp(heat, 0.0, 1.0));

  float rawAlpha = clamp(0.28 + 0.58 * fresnel + 0.14 * contourLine + 0.25 * heat, 0.08, 0.86);
  float alpha = clamp(rawAlpha * uOpacity, 0.0, 0.86);
  if (startedInside) {
    alpha *= 0.45;
  }
  if (alpha <= 0.005) discard;

  fragColor = vec4(color, alpha);
}
