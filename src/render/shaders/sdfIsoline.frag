// Custom WebGL2 (GLSL ES 3.00) Floor / Slice SDF Isolines & Gradient Field Shader
// (Opsi A, Section 4.2, 4.5 & 6.3).
//
// Evaluates either the static Composite Smooth-Min Door SDF (M2) or the full
// Implicit Swept Volume SDF (M4) on a horizontal plane slice at height uSliceY
// (default 1.02 m = lever handle height, or 0.02 m = floor), rendering anti-aliased
// fwidth() isoline contours, interior/exterior coloring, cell-centered GPU gradient
// direction ticks, and live penetration hotspots.

in vec3 vWorldPos;

layout(location = 0) out vec4 fragColor;

// Angle & mode controls
uniform float uTheta;            // active door angle (static SDF mode, M2)
uniform float uThetaMin;         // swept min angle (SVSDF mode, M4)
uniform float uThetaMax;         // swept max angle (SVSDF mode, M4)
uniform float uUseSwept;         // 0.0 = static Composite SDF, 1.0 = Implicit SVSDF
uniform float uSliceY;           // evaluation height Y (1.02 m handle / 0.02 m floor)

// Composite door geometry (matches DEFAULT_DOOR_CONFIG in compositeDoorSdf.ts)
uniform vec3  uHingePos;         // (-0.5, 0.0, 0.0)
uniform vec3  uDoorHalfExtents;  // (0.50, 1.10, 0.04)
uniform float uCornerRadius;     // rho in {0.0, 0.01, 0.03}
uniform float uSmoothMinK;       // k = 0.02
uniform float uHandleLength;     // 0.14
uniform float uHandleRadius;     // 0.02
uniform float uHandlePosXRatio;  // 0.88
uniform float uHandlePosY;       // 1.02
uniform float uHandleOffsetZ;    // 0.07
uniform float uHingeRadius;      // 0.045

// Visual controls & contact telemetry
uniform float uOpacity;
uniform float uShowGradientField; // 0.0 or 1.0
uniform float uHasContact;        // 0.0 or 1.0
uniform vec3  uContactPos;        // world-space contact point
uniform float uPenetrationDepth;  // meters

const float INV_PHI    = 0.61803398875;
const float EPS_STATIC = 1e-6;

// ---------------------------------------------------------------------------
// Exact Composite Door SDF & Implicit SVSDF (parity with src/core/)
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

vec3 worldToHingeLocal(vec3 p, float theta) {
  vec3 rel = p - uHingePos;
  float c = cos(theta);
  float s = sin(theta);
  return vec3(c * rel.x - s * rel.z, rel.y, s * rel.x + c * rel.z);
}

float evalCompositeDoorSdfLocal(vec3 pLocal) {
  vec3 pLeaf = pLocal - vec3(uDoorHalfExtents.x, uDoorHalfExtents.y, 0.0);
  float fLeaf = sdRoundedBox(pLeaf, uDoorHalfExtents, uCornerRadius);

  float width = 2.0 * uDoorHalfExtents.x;
  float height = 2.0 * uDoorHalfExtents.y;
  float hxEnd = uHandlePosXRatio * width;
  float hxStart = hxEnd - uHandleLength;
  float hy = uHandlePosY;
  float hz = uHandleOffsetZ;

  float fH1 = sdCapsule(pLocal, vec3(hxStart, hy, hz),  vec3(hxEnd, hy, hz),  uHandleRadius);
  float fH2 = sdCapsule(pLocal, vec3(hxStart, hy, -hz), vec3(hxEnd, hy, -hz), uHandleRadius);
  float fHinge = sdCapsule(
    pLocal,
    vec3(0.0, uHingeRadius, 0.0),
    vec3(0.0, height - uHingeRadius, 0.0),
    uHingeRadius
  );

  return sminPoly(fLeaf, min(min(fH1, fH2), fHinge), uSmoothMinK);
}

float evalCompositeDoorSdfWorld(vec3 pWorld, float theta) {
  return evalCompositeDoorSdfLocal(worldToHingeLocal(pWorld, theta));
}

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

float evalField(vec3 p) {
  if (uUseSwept > 0.5) {
    float thMin = min(uThetaMin, uThetaMax);
    float thMax = max(uThetaMin, uThetaMax);
    return evalImplicitSvsdf(p, thMin, thMax);
  }
  return evalCompositeDoorSdfWorld(p, uTheta);
}

// Anti-aliased line mask at a specific distance level (uses pre-discard fwidth)
float isoLine(float d, float fwD, float level, float pxWidth) {
  return 1.0 - smoothstep(0.0, fwD * pxWidth, abs(d - level));
}

// Anti-aliased repeating contour lines every `spacing` meters
float repeatingIso(float d, float fwD, float spacing, float pxWidth) {
  float scaled = d / spacing;
  float fwScaled = max(fwD / spacing, 1e-4);
  float distToLine = abs(fract(scaled + 0.5) - 0.5);
  return 1.0 - smoothstep(0.0, fwScaled * pxWidth, distToLine);
}

// Procedural gradient tick arrow inside a 0.25 m grid cell using cell-constant gradient
float gradientTick(vec2 local, vec2 gradDir, float aaWidth) {
  float along = dot(local, gradDir);
  float perp  = abs(local.x * (-gradDir.y) + local.y * gradDir.x);

  float halfStroke = max(0.005, aaWidth * 0.8);
  float feather    = max(0.004, aaWidth * 1.1);

  float shaft = (1.0 - smoothstep(halfStroke, halfStroke + feather, perp))
              * step(-0.045, along) * step(along, 0.055);
  float tipDist = 0.068 - along;
  float head = step(0.025, along) * step(along, 0.068)
             * (1.0 - smoothstep(halfStroke * 0.8, halfStroke * 0.8 + feather, abs(perp - tipDist * 0.65)));
  return clamp(max(shaft, head), 0.0, 1.0);
}

void main() {
  vec3 samplePos = vec3(vWorldPos.x, uSliceY, vWorldPos.z);
  float d = evalField(samplePos);

  // Evaluate screen-space derivatives in uniform control flow BEFORE any discard
  float fwD  = max(fwidth(d), 1e-4);
  float fwXZ = max(length(fwidth(vWorldPos.xz)) * 0.7071, 1e-4);

  // Smooth radial falloff beyond 1.65 m from the surface so the arena stays readable
  float outerFade = 1.0 - smoothstep(0.95, 1.65, d);
  if (outerFade <= 0.005 && d > 0.0) discard;

  // Interior vs Exterior color ramp
  vec3 interiorColor = mix(vec3(0.88, 0.16, 0.20), vec3(1.00, 0.42, 0.22), clamp(-d * 6.0, 0.0, 1.0));
  vec3 exteriorNear  = mix(vec3(0.08, 0.72, 0.88), vec3(0.14, 0.28, 0.46), clamp(d / 1.2, 0.0, 1.0));
  vec3 baseColor = d < 0.0 ? interiorColor : exteriorNear;

  // Standard benchmark isolines: 0.0, 0.10, 0.20, 0.35 m + minor 0.05 m rings
  float zeroContour = isoLine(d, fwD, 0.0, 2.0);
  float keyContours = max(
    isoLine(d, fwD, 0.10, 1.6),
    max(isoLine(d, fwD, 0.20, 1.6), isoLine(d, fwD, 0.35, 1.6))
  );
  float minorContours = repeatingIso(d, fwD, 0.05, 1.0) * 0.35;
  float majorRings    = repeatingIso(d, fwD, 0.25, 1.3) * 0.55;

  vec3 color = baseColor;
  color = mix(color, vec3(0.55, 0.90, 1.00), clamp(minorContours + majorRings * 0.45, 0.0, 0.65));
  color = mix(color, vec3(0.92, 0.98, 1.00), keyContours * 0.85);
  color = mix(color, vec3(1.00, 0.96, 0.40), zeroContour);

  // Cell-centered GPU finite-difference gradient ticks (0.04 m .. 1.15 m exterior band)
  float gradMask = 0.0;
  if (uShowGradientField > 0.5) {
    const float cellSize = 0.25;
    vec2 cellCenter = (floor(vWorldPos.xz / cellSize) + 0.5) * cellSize;
    vec3 cellPos = vec3(cellCenter.x, uSliceY, cellCenter.y);
    float dCell = evalField(cellPos);

    if (dCell > 0.04 && dCell < 1.15) {
      const float h = 0.004;
      float gx = evalField(cellPos + vec3(h, 0.0, 0.0)) - evalField(cellPos - vec3(h, 0.0, 0.0));
      float gz = evalField(cellPos + vec3(0.0, 0.0, h)) - evalField(cellPos - vec3(0.0, 0.0, h));
      vec2 g = vec2(gx, gz);
      float gLen = length(g);
      if (gLen > 1e-6) {
        gradMask = gradientTick(vWorldPos.xz - cellCenter, g / gLen, fwXZ)
                 * (1.0 - smoothstep(0.65, 1.15, dCell));
        color = mix(color, vec3(0.95, 1.00, 0.65), gradMask * 0.85);
      }
    }
  }

  // Contact penetration hotspot disc on the floor slice
  float hotspot = 0.0;
  if (uHasContact > 0.5) {
    float dc = length(vWorldPos.xz - uContactPos.xz);
    float disc = 1.0 - smoothstep(0.06, 0.32, dc);
    hotspot = disc * clamp(0.45 + uPenetrationDepth * 10.0, 0.45, 1.0);
    color = mix(color, vec3(1.0, 0.20, 0.14), hotspot * 0.75);
  }

  float baseAlpha = d < 0.0 ? 0.58 : (0.16 + 0.18 * (1.0 - clamp(d / 0.8, 0.0, 1.0)));
  float lineBoost = max(zeroContour * 0.85, max(keyContours * 0.65, max(minorContours * 0.35, gradMask * 0.65)));
  float alpha = clamp((baseAlpha + lineBoost + hotspot * 0.45) * outerFade * uOpacity, 0.0, 0.92);

  if (alpha <= 0.005) discard;
  fragColor = vec4(color, alpha);
}
