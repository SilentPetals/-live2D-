/**
 * Hakimi Live2D Studio — Stage 4 Offline Webcam Face & Dual-Hand Tracking Engine
 *
 * Open-source stack (100% local offline self-hosted, ZERO runtime CDN requests):
 *   - @mediapipe/tasks-vision@1.4.0 (Apache-2.0):
 *       * FaceLandmarker (478 landmarks + 52 ARKit blendshapes + 4x4 pose matrix)
 *       * GestureRecognizer (single-pass dual 21-keypoint hands + worldLandmarks + 7 trained gestures)
 *   - 1eurofilter@1.3.0 (BSD-3-Clause):
 *       * Speed-adaptive jitter removal with near-zero latency on fast motions
 *
 * Privacy guarantees:
 *   - Video frames stay strictly inside browser memory; never uploaded or saved.
 *   - Camera tracks are explicitly stopped (`track.stop()`) on disable or unload.
 *   - Bottom-left FACE WIREFRAME defaults to pure neon wireframe (no webcam exposure).
 */

import { OneEuroFilter } from '../vendor/one_euro/one_euro_esm.js';
import { LANDMARKS, FINGER_KEYS } from './config.js';

const RAD2DEG = 180 / Math.PI;

// Hardcoded trusted local asset URLs (no dynamic user path input -> zero path traversal risk)
const VENDOR_BASE = new URL('../vendor/mediapipe/', import.meta.url);
const MP_BUNDLE_URL = new URL('vision_bundle.js', VENDOR_BASE).href;
const MP_WASM_URL = new URL('wasm', VENDOR_BASE).href;
const FACE_MODEL_URL = new URL('models/face_landmarker.task', VENDOR_BASE).href;
const GESTURE_MODEL_URL = new URL('models/gesture_recognizer.task', VENDOR_BASE).href;
const POSE_MODEL_URL = new URL('models/pose_landmarker_lite.task', VENDOR_BASE).href;

// Upper-body MediaPipe Pose skeleton edges (shoulders, elbows, wrists)
const POSE_UPPER_CONNECTIONS = [
  [11, 12],
  [11, 13], [13, 15],
  [12, 14], [14, 16],
];

// Wink-Aware Eye Solver tuning profiles (cancels physiological sympathetic squint on open eye!)
const WINK_ASSIST_PROFILES = {
  off: null,
  standard: {
    diffStart: 0.15,
    diffFull: 0.32,
    hiStart: 0.44,
    hiFull: 0.72,
    cancelStrength: 0.78,
    closeBoost: 0.22,
    openSparkle: 0.04,
  },
  strong: {
    diffStart: 0.11,
    diffFull: 0.25,
    hiStart: 0.38,
    hiFull: 0.64,
    cancelStrength: 0.92,
    closeBoost: 0.32,
    openSparkle: 0.06,
  },
};

// MediaPipe GestureRecognizer built-in gesture -> Hakimi Track-1 hand sprite ID
const MP_GESTURE_TO_SPRITE = {
  Open_Palm: 'open',
  Victory: 'peace',
  Pointing_Up: 'point',
  Closed_Fist: 'fist',
  Thumb_Up: 'thumbsup',
  ILoveYou: 'open',
  Thumb_Down: 'fist',
};

const SPRITE_BADGE_LABELS = {
  relaxed: '🕊️ 放松',
  open: '🖐️ 张开',
  peace: '✌️ 比耶',
  point: '☝️ 指点',
  catpaw: '🐾 猫爪',
  fist: '✊ 握拳',
  thumbsup: '👍 点赞',
  ok: '👌 OK',
  three: '3️⃣ 三指',
  heart: '🫰 比心',
};

// Standard 21-point MediaPipe Hand skeleton fallback connections
const FALLBACK_HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];

// Compact face wireframe loop fallbacks (used only if MediaPipe bundle not yet loaded)
const FALLBACK_FACE_LOOPS = {
  oval: [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109, 10],
  leftEye: [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246, 33],
  rightEye: [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466, 263],
  leftBrow: [70, 63, 105, 66, 107],
  rightBrow: [300, 293, 334, 296, 336],
  lipsOuter: [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185, 61],
  lipsInner: [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191, 78],
  nose: [168, 6, 197, 195, 5, 4, 1, 19, 94, 2],
};

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function smoothstep(edge0, edge1, x) {
  const t = clamp((x - edge0) / (edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

function vecSub(a, b) {
  return { x: a.x - b.x, y: a.y - b.y, z: (a.z || 0) - (b.z || 0) };
}

function vecLen(v) {
  return Math.hypot(v.x, v.y, v.z || 0);
}

function vecDot(a, b) {
  return a.x * b.x + a.y * b.y + (a.z || 0) * (b.z || 0);
}

function vecCross(a, b) {
  return {
    x: a.y * b.z - a.z * b.y,
    y: a.z * b.x - a.x * b.z,
    z: a.x * b.y - a.y * b.x,
  };
}

function angleBetweenVecs(a, b) {
  const la = vecLen(a);
  const lb = vecLen(b);
  if (la < 1e-6 || lb < 1e-6) return 0;
  return Math.acos(clamp(vecDot(a, b) / (la * lb), -1, 1));
}

/**
 * Manages a keyed dictionary of 1€ Filters with unified smoothing parameter updates.
 */
class OneEuroBank {
  constructor(smoothing = 0.45) {
    this.filters = new Map();
    this.smoothing = smoothing;
    this._computeParams(smoothing);
  }

  _computeParams(s) {
    // s in [0 = crisp/raw .. 1 = ultra-smooth]
    // Higher smoothing -> lower minCutoff (filters tiny jitter harder) & gentle beta
    this.minCutoff = 3.2 - s * 2.55; // 3.2 Hz -> 0.65 Hz
    this.beta = 0.22 - s * 0.16;     // 0.22 -> 0.06
    this.dCutoff = 1.0;
  }

  setSmoothing(s) {
    this.smoothing = clamp(s, 0, 1);
    this._computeParams(this.smoothing);
    for (const f of this.filters.values()) {
      f.setMinCutoff(this.minCutoff);
      f.setBeta(this.beta);
    }
  }

  filter(key, value, timeSec, cutoffScale = 1.0) {
    let f = this.filters.get(key);
    if (!f) {
      f = new OneEuroFilter(30, this.minCutoff * cutoffScale, this.beta * cutoffScale, this.dCutoff);
      this.filters.set(key, f);
    }
    return f.filter(value, timeSec);
  }

  reset(prefix = null) {
    if (!prefix) {
      for (const f of this.filters.values()) f.reset();
      return;
    }
    for (const [k, f] of this.filters.entries()) {
      if (k.startsWith(prefix)) f.reset();
    }
  }
}

/**
 * Decompose MediaPipe FaceGeometry 4x4 pose matrix into head Euler angles (degrees).
 * Handles both column-major (OpenGL / MediaPipe default) and row-major defensively.
 */
function extractHeadEulerFromMatrix(matrix) {
  if (!matrix || !matrix.data || matrix.data.length < 16) return null;
  const m = matrix.data;

  // Detect column-major vs row-major via translation column (tz sits at m[14] in col-major, m[11] in row-major)
  const isRowMajor = Math.abs(m[11]) > 0.5 && Math.abs(m[14]) < 0.05;
  const at = (r, c) => (isRowMajor ? m[r * 4 + c] : m[c * 4 + r]);

  const r00 = at(0, 0), r01 = at(0, 1), r02 = at(0, 2);
  const r10 = at(1, 0), r11 = at(1, 1), r12 = at(1, 2);
  const r22 = at(2, 2);

  // MediaPipe camera coords: +X right (raw image), +Y up, +Z out of screen toward subject
  // Nose normal = local +Z axis = (r02, r12, r22)
  const rawYawDeg = Math.atan2(r02, Math.max(0.05, r22)) * RAD2DEG;
  const rawPitchDeg = Math.atan2(r12, Math.hypot(r02, r22)) * RAD2DEG;
  // Face local +Y axis = (r01, r11); tilting top toward raw-left (-X) gives r01 < 0 -> +roll
  const rawRollDeg = Math.atan2(-r01, r11) * RAD2DEG;

  if (!Number.isFinite(rawYawDeg) || !Number.isFinite(rawPitchDeg) || !Number.isFinite(rawRollDeg)) {
    return null;
  }
  // Sanity fallback if matrix is degenerate
  if (Math.hypot(r00, r10) < 0.2) return null;
  return { yaw: rawYawDeg, pitch: rawPitchDeg, roll: rawRollDeg };
}

/**
 * Geometric fallback for head yaw/pitch/roll from 478 normalized face landmarks
 * (used if transformation matrix is absent).
 */
function extractHeadEulerFromLandmarks(lms) {
  if (!lms || lms.length < 264) return { yaw: 0, pitch: 0, roll: 0 };
  const nose = lms[1];
  const leftEye = lms[33];
  const rightEye = lms[263];
  const forehead = lms[10];
  const chin = lms[152];

  const eyeMidX = (leftEye.x + rightEye.x) * 0.5;
  const eyeMidY = (leftEye.y + rightEye.y) * 0.5;
  const faceW = Math.max(0.04, Math.hypot(rightEye.x - leftEye.x, rightEye.y - leftEye.y));
  const faceH = Math.max(0.05, Math.hypot(chin.x - forehead.x, chin.y - forehead.y));

  // Nose shift relative to eye midpoint -> yaw/pitch
  const rawYaw = ((nose.x - eyeMidX) / faceW) * 58;
  const noseRatioY = (nose.y - forehead.y) / faceH;
  const rawPitch = (0.56 - noseRatioY) * 72;
  // Eye line slope -> roll (in image Y-down coords, rightEye.y < leftEye.y means tilting left in raw image)
  const rawRoll = -Math.atan2(rightEye.y - leftEye.y, rightEye.x - leftEye.x) * RAD2DEG;

  return { yaw: rawYaw, pitch: rawPitch, roll: rawRoll };
}

/**
 * Build a complete procedural 478-landmark + 52-blendshape + dual-hand frame
 * for zero-camera demo testing and automated verification.
 */
function buildDemoTrackingFrame(t) {
  const yawDeg = Math.sin(t * 1.15) * 18;
  const pitchDeg = Math.sin(t * 0.78 + 0.5) * 10;
  const rollDeg = Math.sin(t * 0.92 - 0.3) * 9;

  // Periodic cute blink + smile + talking cycle
  const blinkCycle = t % 3.2;
  const blink = blinkCycle > 2.95 ? Math.sin(((blinkCycle - 2.95) / 0.25) * Math.PI) : 0;
  const winkL = (t % 7.5 > 5.0 && t % 7.5 < 5.7) ? Math.sin(((t % 7.5 - 5.0) / 0.7) * Math.PI) : 0;
  const smile = 0.45 + 0.45 * Math.sin(t * 0.85);
  const jawOpen = Math.max(0, Math.sin(t * 3.1) * 0.48 + Math.sin(t * 5.3) * 0.18);

  // Build 4x4 column-major rotation matrix matching MediaPipe FaceGeometry conventions
  const cy = Math.cos(-yawDeg / RAD2DEG), sy = Math.sin(-yawDeg / RAD2DEG);
  const cp = Math.cos(pitchDeg / RAD2DEG), sp = Math.sin(pitchDeg / RAD2DEG);
  const cr = Math.cos(rollDeg / RAD2DEG), sr = Math.sin(rollDeg / RAD2DEG);

  // R = Rz(roll) * Ry(yaw) * Rx(-pitch) -> column-major array
  const r00 = cr * cy;
  const r10 = sr * cy;
  const r20 = -sy;
  const r01 = cr * sy * sp - sr * cp;
  const r11 = sr * sy * sp + cr * cp;
  const r21 = cy * sp;
  const r02 = cr * sy * cp + sr * sp;
  const r12 = sr * sy * cp - cr * sp;
  const r22 = cy * cp;

  const matrix = {
    rows: 4,
    columns: 4,
    data: [
      r00, r10, r20, 0,
      r01, r11, r21, 0,
      r02, r12, r22, 0,
      0, 0, -52, 1,
    ],
  };

  // Build normalized 478 face landmarks (projected 3D oval, eyes, brows, nose, lips)
  const lms = Array.from({ length: 478 }, () => ({ x: 0.5, y: 0.46, z: 0 }));
  const cx = 0.5 - Math.sin(yawDeg / RAD2DEG) * 0.03;
  const cyPos = 0.46 - Math.sin(pitchDeg / RAD2DEG) * 0.025;
  const rx = 0.135;
  const ry = 0.21;
  const proj = (lx, ly, lz = 0) => {
    // Rotate local face point
    const x1 = lx * r00 + ly * r01 + lz * r02;
    const y1 = lx * r10 + ly * r11 + lz * r12;
    const z1 = lx * r20 + ly * r21 + lz * r22;
    return { x: cx + x1, y: cyPos - y1, z: -z1 };
  };

  // Face oval loop
  const ovalIds = FALLBACK_FACE_LOOPS.oval;
  for (let i = 0; i < ovalIds.length - 1; i++) {
    const a = (i / (ovalIds.length - 1)) * Math.PI * 2 - Math.PI / 2;
    const lx = Math.cos(a) * rx;
    const ly = -Math.sin(a) * ry * (Math.sin(a) > 0 ? 1.05 : 0.96);
    lms[ovalIds[i]] = proj(lx, ly, -0.02);
  }
  // Eyes
  const setEye = (ids, ex, openAmt) => {
    const n = ids.length - 1;
    for (let i = 0; i < n; i++) {
      const a = (i / n) * Math.PI * 2;
      const lx = ex + Math.cos(a) * 0.032;
      const ly = 0.038 + Math.sin(a) * 0.015 * Math.max(0.08, openAmt);
      lms[ids[i]] = proj(lx, ly, 0.03);
    }
  };
  setEye(FALLBACK_FACE_LOOPS.leftEye, -0.052, 1 - blink);
  setEye(FALLBACK_FACE_LOOPS.rightEye, 0.052, 1 - Math.max(blink, winkL));
  // Irises (468..477)
  const gx = Math.sin(t * 1.15) * 0.008;
  const gy = Math.sin(t * 0.78) * 0.004;
  for (let k = 0; k < 5; k++) {
    const a = (k / 4) * Math.PI * 2;
    const r = k === 0 ? 0 : 0.009;
    lms[468 + k] = proj(-0.052 + gx + Math.cos(a) * r, 0.038 + gy + Math.sin(a) * r, 0.035);
    lms[473 + k] = proj(0.052 + gx + Math.cos(a) * r, 0.038 + gy + Math.sin(a) * r, 0.035);
  }
  // Brows
  FALLBACK_FACE_LOOPS.leftBrow.forEach((id, idx) => {
    const u = idx / 4;
    lms[id] = proj(-0.085 + u * 0.062, 0.082 + Math.sin(u * Math.PI) * 0.014 + smile * 0.006, 0.035);
  });
  FALLBACK_FACE_LOOPS.rightBrow.forEach((id, idx) => {
    const u = idx / 4;
    lms[id] = proj(0.085 - u * 0.062, 0.082 + Math.sin(u * Math.PI) * 0.014 + smile * 0.006, 0.035);
  });
  // Nose bridge
  FALLBACK_FACE_LOOPS.nose.forEach((id, idx) => {
    const u = idx / (FALLBACK_FACE_LOOPS.nose.length - 1);
    lms[id] = proj(0, 0.055 - u * 0.095, 0.04 + Math.sin(u * Math.PI) * 0.032);
  });
  // Lips
  const setLips = (ids, w, h) => {
    const n = ids.length - 1;
    for (let i = 0; i < n; i++) {
      const a = (i / n) * Math.PI * 2;
      const smileLift = Math.pow(Math.cos(a), 2) * smile * 0.014;
      lms[ids[i]] = proj(Math.cos(a) * w, -0.092 + Math.sin(a) * h + smileLift, 0.042);
    }
  };
  setLips(FALLBACK_FACE_LOOPS.lipsOuter, 0.046, 0.016 + jawOpen * 0.034);
  setLips(FALLBACK_FACE_LOOPS.lipsInner, 0.034, 0.004 + jawOpen * 0.028);

  const cats = [
    { categoryName: 'eyeBlinkLeft', score: Math.max(blink, winkL) },
    // Simulate realistic slight sympathetic squint (~24%) on the open eye during a Wink
    { categoryName: 'eyeBlinkRight', score: Math.max(blink, winkL * 0.24) },
    { categoryName: 'eyeSquintLeft', score: smile * 0.45 },
    { categoryName: 'eyeSquintRight', score: smile * 0.45 },
    { categoryName: 'cheekSquintLeft', score: smile * 0.55 },
    { categoryName: 'cheekSquintRight', score: smile * 0.55 },
    { categoryName: 'eyeLookInLeft', score: Math.max(0, -Math.sin(t * 1.15) * 0.55) },
    { categoryName: 'eyeLookOutLeft', score: Math.max(0, Math.sin(t * 1.15) * 0.55) },
    { categoryName: 'eyeLookInRight', score: Math.max(0, Math.sin(t * 1.15) * 0.55) },
    { categoryName: 'eyeLookOutRight', score: Math.max(0, -Math.sin(t * 1.15) * 0.55) },
    { categoryName: 'eyeLookUpLeft', score: Math.max(0, Math.sin(t * 0.78) * 0.45) },
    { categoryName: 'eyeLookUpRight', score: Math.max(0, Math.sin(t * 0.78) * 0.45) },
    { categoryName: 'eyeLookDownLeft', score: Math.max(0, -Math.sin(t * 0.78) * 0.45) },
    { categoryName: 'eyeLookDownRight', score: Math.max(0, -Math.sin(t * 0.78) * 0.45) },
    { categoryName: 'browInnerUp', score: 0.22 + smile * 0.3 },
    { categoryName: 'browOuterUpLeft', score: 0.15 + smile * 0.25 },
    { categoryName: 'browOuterUpRight', score: 0.15 + smile * 0.25 },
    { categoryName: 'browDownLeft', score: 0.04 },
    { categoryName: 'browDownRight', score: 0.04 },
    { categoryName: 'jawOpen', score: jawOpen },
    { categoryName: 'mouthSmileLeft', score: smile },
    { categoryName: 'mouthSmileRight', score: smile },
    { categoryName: 'mouthFrownLeft', score: 0.02 },
    { categoryName: 'mouthFrownRight', score: 0.02 },
    { categoryName: 'mouthPucker', score: 0.03 },
    { categoryName: 'mouthFunnel', score: jawOpen * 0.2 },
  ];

  // Build synthetic right hand waving + cycling peace/open/fist
  const waveCycle = Math.floor(t / 2.6) % 3;
  const curls =
    waveCycle === 0
      ? [0.05, 0.04, 0.04, 0.05, 0.06] // Open palm
      : waveCycle === 1
      ? [0.88, 0.04, 0.05, 0.92, 0.94] // Peace V-sign
      : [0.08, 0.88, 0.92, 0.94, 0.95]; // Thumbs up
  const gestureName =
    waveCycle === 0 ? 'Open_Palm' : waveCycle === 1 ? 'Victory' : 'Thumb_Up';

  const makeDemoHand = (isRightSubject, wx, wy, fingerCurls) => {
    const sign = isRightSubject ? -1 : 1; // raw camera space (unmirrored)
    const pts2d = [];
    const pts3d = [];
    // Wrist 0
    pts2d.push({ x: wx, y: wy, z: 0 });
    pts3d.push({ x: 0, y: 0, z: 0 });

    const baseX = [0.035 * sign, 0.022 * sign, 0.004 * sign, -0.015 * sign, -0.033 * sign];
    const baseY = [-0.028, -0.068, -0.072, -0.066, -0.056];
    const segLen = [0.024, 0.029, 0.031, 0.028, 0.023];

    for (let f = 0; f < 5; f++) {
      const c = fingerCurls[f];
      let px = baseX[f];
      let py = baseY[f];
      let pz = 0;
      const spreadX = (f === 0 ? 0.55 : (2 - f) * 0.18) * sign;
      for (let j = 0; j < 4; j++) {
        if (j === 0) {
          pts3d.push({ x: px, y: py, z: pz });
          pts2d.push({ x: wx + px, y: wy + py, z: pz });
        } else {
          const bend = c * (j === 1 ? 0.65 : j === 2 ? 1.55 : 2.25);
          const L = segLen[f] * (j === 1 ? 1.0 : j === 2 ? 0.78 : 0.65);
          const dx = spreadX * L * 0.45 * (1 - c * 0.7);
          const dy = -Math.cos(bend) * L;
          const dz = Math.sin(bend) * L; // curls toward camera (+Z in palm front)
          px += dx;
          py += dy;
          pz += dz;
          pts3d.push({ x: px, y: py, z: pz });
          pts2d.push({ x: wx + px, y: wy + py, z: pz * 0.5 });
        }
      }
    }
    return { pts2d, pts3d };
  };

  // In raw camera coords, subject's right hand is on raw-LEFT (x ~ 0.24), which mirrors to screen-RIGHT (0.76)!
  const waveX = 0.24 + Math.sin(t * 3.0) * 0.045;
  const waveY = 0.52 + Math.cos(t * 3.0) * 0.035;
  const rHand = makeDemoHand(true, waveX, waveY, curls);

  // Synthetic 33-point upper-body Pose matching the demo head & waving right arm (for Option 1B preview)
  const poseLms = new Array(33).fill(null).map(() => ({ x: 0.5, y: 0.8, z: 0, visibility: 0.1 }));
  const leanX = Math.sin(t * 0.85) * 0.018;
  const rollShiftY = Math.sin(t * 0.95) * 0.014;
  // Subject LEFT (raw right x > 0.5 -> mirrored screen LEFT): resting gently at side
  poseLms[11] = { x: 0.64 + leanX, y: 0.66 - rollShiftY, z: 0, visibility: 0.96 };
  poseLms[13] = { x: 0.71 + leanX, y: 0.83 - rollShiftY, z: 0, visibility: 0.92 };
  poseLms[15] = { x: 0.74 + leanX, y: 0.95 - rollShiftY, z: -0.02, visibility: 0.82 };
  poseLms[19] = { x: 0.75 + leanX, y: 0.99 - rollShiftY, z: -0.03, visibility: 0.75 };
  // Subject RIGHT (raw left x < 0.5 -> mirrored screen RIGHT): raised & waving cleanly!
  poseLms[12] = { x: 0.36 + leanX, y: 0.66 + rollShiftY, z: 0, visibility: 0.97 };
  poseLms[14] = { x: 0.25 + leanX + Math.sin(t * 3.0) * 0.018, y: 0.74 + rollShiftY, z: -0.04, visibility: 0.95 };
  poseLms[16] = { x: waveX, y: waveY + 0.02, z: -0.08, visibility: 0.94 };
  poseLms[20] = { x: waveX - 0.015, y: waveY - 0.04, z: -0.10, visibility: 0.90 };

  return {
    faceResult: {
      faceLandmarks: [lms],
      faceBlendshapes: [{ categories: cats }],
      facialTransformationMatrixes: [matrix],
    },
    handResult: {
      landmarks: [rHand.pts2d],
      worldLandmarks: [rHand.pts3d],
      handedness: [[{ categoryName: 'Right', displayName: 'Right', score: 0.98 }]],
      gestures: [[{ categoryName: gestureName, displayName: gestureName, score: 0.94 }]],
    },
    poseResult: {
      landmarks: [poseLms],
    },
  };
}

/**
 * Compute aspect-ratio-corrected Eye Aspect Ratio (EAR) from MediaPipe 478 face landmarks.
 * Provides a secondary geometric blink signal less vulnerable to eyeglass lens glare.
 */
function computeEyeAspectRatios(lms, aspect = 16 / 9) {
  if (!lms || lms.length < 390) return null;
  const d = (i, j) => {
    const a = lms[i];
    const b = lms[j];
    if (!a || !b) return 0;
    return Math.hypot((a.x - b.x) * aspect, a.y - b.y);
  };
  // Subject's RIGHT eye (33..133) and LEFT eye (263..362)
  const wR = d(33, 133);
  const wL = d(263, 362);
  if (wR < 1e-4 || wL < 1e-4) return null;
  const earSubjectR = (d(159, 145) + d(158, 153) + d(160, 144)) / (3 * wR);
  const earSubjectL = (d(386, 374) + d(385, 380) + d(387, 373)) / (3 * wL);
  return { earSubjectL, earSubjectR };
}

export class Live2DTracker {
  constructor(options = {}) {
    this.onFaceFrame = options.onFaceFrame || (() => {});
    this.onHandFrame = options.onHandFrame || (() => {});
    this.onStatusChange = options.onStatusChange || (() => {});
    this.onSettingsChange = options.onSettingsChange || (() => {});

    this.wireframeCanvas = options.wireframeCanvas || null;
    this.wireframeCtx = this.wireframeCanvas ? this.wireframeCanvas.getContext('2d') : null;

    // Runtime state
    this.status = 'idle'; // 'idle' | 'loading' | 'running' | 'simulating' | 'error'
    this.statusText = '未启动';
    this.errorMessage = '';
    this.delegateUsed = 'GPU';
    this.running = false;
    this.simulating = false;

    // User-configurable tracking options
    this.handTrackingEnabled = false; // Default OFF per user choice A3 (one-click enable)
    this.handTrackMode = 'rig5';      // 'rig5' (5-finger live) | 'sprite' (10 cel-shaded signs)
    this.mirror = true;
    this.privacyWireframe = true;     // Pure neon wireframe by default (zero face exposure)
    this.renderWireframeEnabled = true; // Skips 2D HUD rendering when bottom-left dock is hidden
    this.smoothing = 0.45;            // 0..1 -> 1€ Filter parameters
    this.sensitivity = 1.05;          // 0.5..1.8 head/body gain

    // Stage 4.1 / 4.2: Glasses Optimization, Wink Solver & Option 1B Pose-Fused Hand Controls
    this.glassesMode = true;          // Dual-source Blendshape+EAR fusion + baseline norm + gaze stabilization
    this.linkedBlink = true;          // Anti-glare symmetric blink (decoupled from glassesMode, Wink-aware!)
    this.winkAssist = 'standard';     // 'off' | 'standard' | 'strong' — cancels sympathetic open-eye squint
    this.blinkSensitivity = 1.25;     // 0.6..2.2 blink closure gain
    this.wideFOV = true;              // 1280x720 16:9 widescreen (avoids 25% horizontal crop on monitor cams)
    this.selectedDeviceId = '';       // Empty = system default camera
    this.cameras = [];                // Discovered videoinput devices
    this.poseAssistEnabled = true;    // Stage 4.2 Option 1B: PoseLandmarker elbow/wrist fusion + upper-body lean
    this.handLiftOffset = 65;         // -40..180 upward boost for top-bezel monitor webcams
    this.handRangeGain = 1.22;        // 0.7..1.8 desk-level hand reach multiplier

    // Internal MediaPipe instances (lazy-loaded strictly from local studio/vendor/)
    this._mpModule = null;
    this._wasmFileset = null;
    this._faceLandmarker = null;
    this._gestureRecognizer = null;
    this._poseLandmarker = null;
    this._handLoading = false;
    this._poseLoading = false;

    // Webcam & loop handles
    this._video = null;
    this._stream = null;
    this._rafId = null;
    this._lastVideoTime = -1;
    this._lastInferTs = 0;
    this._demoStartTs = 0;
    this._lastTelemetryEmitMs = 0;

    // Calibration & smoothing
    this.filterBank = new OneEuroBank(this.smoothing);
    this.neutralOffset = { yaw: 0, pitch: 0, roll: 0 };
    this._lastRawEuler = { yaw: 0, pitch: 0, roll: 0 };
    this._autoCalibSamples = 0;
    this._autoCalibSum = { yaw: 0, pitch: 0, roll: 0, blinkL: 0, blinkR: 0, earL: 0, earR: 0, eyeCount: 0 };

    // Two-state personal eye calibration (open baseline + optional 1.2s closed-eye peak)
    this.eyeCalib = {
      openBlinkL: 0.12,
      openBlinkR: 0.12,
      closeBlinkL: null,
      closeBlinkR: null,
      openEarL: 0.28,
      openEarR: 0.28,
      closeEarL: null,
      closeEarR: null,
      calibratedOpen: false,
      calibratedClose: false,
    };
    this._lastRawEyes = { blinkL: 0, blinkR: 0, earL: 0.28, earR: 0.28 };
    this._closeCalib = {
      active: false,
      endAt: 0,
      maxBlinkL: 0,
      maxBlinkR: 0,
      minEarL: 1,
      minEarR: 1,
      frames: 0,
    };

    // Latest face reference box for distance-invariant hand IK mapping
    this._lastFaceAnchor = { cx: 0.5, cy: 0.45, scale: 0.28, seenAt: 0 };

    // Per-hand tracking memory (Pose↔Hand zero-jump offset + 420ms anti-drop hold + soft return)
    this._handMem = {
      L: {
        lastSeen: 0,
        lastHandSeen: 0,
        facing: 'palm',
        spriteHistory: [],
        stableSign: 'open',
        badge: '',
        lastOut: null,
        lastLms: null,
        poseOffsetX: 0,
        poseOffsetY: 0,
        hasPoseOffset: false,
        source: 'none',
      },
      R: {
        lastSeen: 0,
        lastHandSeen: 0,
        facing: 'palm',
        spriteHistory: [],
        stableSign: 'open',
        badge: '',
        lastOut: null,
        lastLms: null,
        poseOffsetX: 0,
        poseOffsetY: 0,
        hasPoseOffset: false,
        source: 'none',
      },
    };

    // Option 1B Pose upper-body neutral baseline (shoulder tilt + horizontal lean)
    this._lastPoseBody = { rollDeg: 0, shiftX: 0.5, seenAt: 0 };
    this._neutralPoseBody = { rollDeg: 0, shiftX: 0.5, calibrated: false };

    // Latest raw detections for neon wireframe overlay
    this._latestFaceLms = null;
    this._latestHands = [];
    this._latestPoseLms = null;
    this.stats = {
      faceDetected: false,
      poseDetected: false,
      handsDetected: 0,
      inferenceMs: 0,
      handBadges: { L: '', R: '' },
      handSources: { L: '', R: '' },
      faceCy: 0.45,
      rawBlinkL: 0,
      rawBlinkR: 0,
      openBaseL: 0.12,
      openBaseR: 0.12,
      closePeakL: null,
      closePeakR: null,
      closeCalibActive: false,
      closeCalibRemainMs: 0,
      winkSide: '',
    };
  }

  _emitStatus(status, text, errorMsg = '') {
    this.status = status;
    this.statusText = text;
    this.errorMessage = errorMsg;
    this.onStatusChange({
      status: this.status,
      statusText: this.statusText,
      errorMessage: this.errorMessage,
      delegate: this.delegateUsed,
      handTrackingEnabled: this.handTrackingEnabled,
      handLoading: this._handLoading,
      poseAssistEnabled: this.poseAssistEnabled,
      poseLoading: this._poseLoading,
      glassesMode: this.glassesMode,
      linkedBlink: this.linkedBlink,
      winkAssist: this.winkAssist,
      wideFOV: this.wideFOV,
      cameras: this.cameras,
      selectedDeviceId: this.selectedDeviceId,
      stats: this.stats,
    });
  }

  setSmoothing(val) {
    this.smoothing = clamp(Number(val) || 0, 0, 1);
    this.filterBank.setSmoothing(this.smoothing);
  }

  setSensitivity(val) {
    this.sensitivity = clamp(Number(val) || 1, 0.5, 1.8);
  }

  setMirror(enabled) {
    this.mirror = Boolean(enabled);
    this.filterBank.reset();
  }

  setPrivacyWireframe(enabled) {
    this.privacyWireframe = Boolean(enabled);
  }

  setRenderWireframeEnabled(enabled) {
    this.renderWireframeEnabled = Boolean(enabled);
    if (this.renderWireframeEnabled && (this.running || this.simulating)) {
      this._renderWireframe();
    }
  }

  setHandTrackMode(mode) {
    this.handTrackMode = mode === 'sprite' ? 'sprite' : 'rig5';
  }

  setGlassesMode(enabled) {
    this.glassesMode = Boolean(enabled);
    this.filterBank.reset('face:eye');
    this.filterBank.reset('face:gaze');
    this._emitStatus(this.status, this.statusText, this.errorMessage);
  }

  setLinkedBlink(enabled) {
    this.linkedBlink = Boolean(enabled);
    this._emitStatus(this.status, this.statusText, this.errorMessage);
  }

  setWinkAssist(mode) {
    this.winkAssist = mode === 'off' || mode === 'strong' ? mode : 'standard';
    this.filterBank.reset('face:eye');
    this._emitStatus(this.status, this.statusText, this.errorMessage);
  }

  /**
   * Exports all user-tuned tracking settings & personal eye calibrations for localStorage persistence.
   */
  exportSettings() {
    return {
      glassesMode: this.glassesMode,
      linkedBlink: this.linkedBlink,
      winkAssist: this.winkAssist,
      blinkSensitivity: this.blinkSensitivity,
      wideFOV: this.wideFOV,
      mirror: this.mirror,
      privacyWireframe: this.privacyWireframe,
      smoothing: this.smoothing,
      sensitivity: this.sensitivity,
      handTrackMode: this.handTrackMode,
      poseAssistEnabled: this.poseAssistEnabled,
      handLiftOffset: this.handLiftOffset,
      handRangeGain: this.handRangeGain,
      selectedDeviceId: this.selectedDeviceId,
      eyeCalib: { ...this.eyeCalib },
    };
  }

  /**
   * Restores validated tracking settings & personal eye calibrations from localStorage.
   */
  importSettings(cfg) {
    if (!cfg || typeof cfg !== 'object') return;
    if (typeof cfg.glassesMode === 'boolean') this.glassesMode = cfg.glassesMode;
    if (typeof cfg.linkedBlink === 'boolean') this.linkedBlink = cfg.linkedBlink;
    if (cfg.winkAssist === 'off' || cfg.winkAssist === 'standard' || cfg.winkAssist === 'strong') {
      this.winkAssist = cfg.winkAssist;
    }
    if (typeof cfg.blinkSensitivity === 'number' && Number.isFinite(cfg.blinkSensitivity)) {
      this.blinkSensitivity = clamp(cfg.blinkSensitivity, 0.6, 2.2);
    }
    if (typeof cfg.wideFOV === 'boolean') this.wideFOV = cfg.wideFOV;
    if (typeof cfg.mirror === 'boolean') this.mirror = cfg.mirror;
    if (typeof cfg.privacyWireframe === 'boolean') this.privacyWireframe = cfg.privacyWireframe;
    if (typeof cfg.smoothing === 'number' && Number.isFinite(cfg.smoothing)) {
      this.setSmoothing(cfg.smoothing);
    }
    if (typeof cfg.sensitivity === 'number' && Number.isFinite(cfg.sensitivity)) {
      this.setSensitivity(cfg.sensitivity);
    }
    if (cfg.handTrackMode === 'sprite' || cfg.handTrackMode === 'rig5') {
      this.handTrackMode = cfg.handTrackMode;
    }
    if (typeof cfg.poseAssistEnabled === 'boolean') this.poseAssistEnabled = cfg.poseAssistEnabled;
    if (typeof cfg.handLiftOffset === 'number' && Number.isFinite(cfg.handLiftOffset)) {
      this.setHandLiftOffset(cfg.handLiftOffset);
    }
    if (typeof cfg.handRangeGain === 'number' && Number.isFinite(cfg.handRangeGain)) {
      this.setHandRangeGain(cfg.handRangeGain);
    }
    if (typeof cfg.selectedDeviceId === 'string') {
      this.selectedDeviceId = cfg.selectedDeviceId;
    }
    if (cfg.eyeCalib && typeof cfg.eyeCalib === 'object') {
      const ec = cfg.eyeCalib;
      const numOr = (v, lo, hi, fb) =>
        typeof v === 'number' && Number.isFinite(v) ? clamp(v, lo, hi) : fb;
      this.eyeCalib.openBlinkL = numOr(ec.openBlinkL, 0.02, 0.55, this.eyeCalib.openBlinkL);
      this.eyeCalib.openBlinkR = numOr(ec.openBlinkR, 0.02, 0.55, this.eyeCalib.openBlinkR);
      this.eyeCalib.openEarL = numOr(ec.openEarL, 0.10, 0.55, this.eyeCalib.openEarL);
      this.eyeCalib.openEarR = numOr(ec.openEarR, 0.10, 0.55, this.eyeCalib.openEarR);
      this.eyeCalib.closeBlinkL = ec.closeBlinkL !== null ? numOr(ec.closeBlinkL, 0.20, 0.98, null) : null;
      this.eyeCalib.closeBlinkR = ec.closeBlinkR !== null ? numOr(ec.closeBlinkR, 0.20, 0.98, null) : null;
      this.eyeCalib.closeEarL = ec.closeEarL !== null ? numOr(ec.closeEarL, 0.02, 0.45, null) : null;
      this.eyeCalib.closeEarR = ec.closeEarR !== null ? numOr(ec.closeEarR, 0.02, 0.45, null) : null;
      this.eyeCalib.calibratedOpen = Boolean(ec.calibratedOpen);
      this.eyeCalib.calibratedClose = Boolean(ec.calibratedClose && this.eyeCalib.closeBlinkL !== null);
      this.stats.openBaseL = this.eyeCalib.openBlinkL;
      this.stats.openBaseR = this.eyeCalib.openBlinkR;
      this.stats.closePeakL = this.eyeCalib.closeBlinkL;
      this.stats.closePeakR = this.eyeCalib.closeBlinkR;
    }
  }

  resetEyeCalibration() {
    this.eyeCalib = {
      openBlinkL: 0.12,
      openBlinkR: 0.12,
      closeBlinkL: null,
      closeBlinkR: null,
      openEarL: 0.28,
      openEarR: 0.28,
      closeEarL: null,
      closeEarR: null,
      calibratedOpen: false,
      calibratedClose: false,
    };
    this.stats.openBaseL = 0.12;
    this.stats.openBaseR = 0.12;
    this.stats.closePeakL = null;
    this.stats.closePeakR = null;
    this._emitStatus(this.status, this.statusText, '');
  }

  setBlinkSensitivity(val) {
    this.blinkSensitivity = clamp(Number(val) || 1.25, 0.6, 2.2);
  }

  setHandLiftOffset(val) {
    this.handLiftOffset = clamp(Number(val) || 0, -40, 180);
  }

  setHandRangeGain(val) {
    this.handRangeGain = clamp(Number(val) || 1.2, 0.7, 1.8);
  }

  async setWideFOV(enabled) {
    const next = Boolean(enabled);
    if (next === this.wideFOV) return;
    this.wideFOV = next;
    this._emitStatus(this.status, this.statusText, this.errorMessage);
    if (this.running) {
      await this.startCamera();
    }
  }

  async setCameraDevice(deviceId) {
    this.selectedDeviceId = deviceId || '';
    if (this.running) {
      await this.startCamera();
    }
  }

  calibrateNeutral() {
    this.neutralOffset = {
      yaw: this._lastRawEuler.yaw,
      pitch: this._lastRawEuler.pitch,
      roll: this._lastRawEuler.roll,
    };
    // Also record personal resting OPEN-EYE baseline (eliminates glasses glare half-lidded droop!)
    const { blinkL, blinkR, earL, earR } = this._lastRawEyes;
    if (blinkL < 0.62) this.eyeCalib.openBlinkL = clamp(blinkL, 0.02, 0.52);
    if (blinkR < 0.62) this.eyeCalib.openBlinkR = clamp(blinkR, 0.02, 0.52);
    if (earL > 0.08) this.eyeCalib.openEarL = clamp(earL, 0.12, 0.50);
    if (earR > 0.08) this.eyeCalib.openEarR = clamp(earR, 0.12, 0.50);
    this.eyeCalib.calibratedOpen = true;
    this.stats.openBaseL = this.eyeCalib.openBlinkL;
    this.stats.openBaseR = this.eyeCalib.openBlinkR;
    // Also zero Option 1B Pose upper-body shoulder tilt/shift if active
    if (performance.now() - this._lastPoseBody.seenAt < 1500) {
      this._neutralPoseBody = {
        rollDeg: this._lastPoseBody.rollDeg,
        shiftX: this._lastPoseBody.shiftX,
        calibrated: true,
      };
    }
    this._autoCalibSamples = 999; // stop auto-calibration once user explicitly calibrates
    this.filterBank.reset('face:');
    this.onSettingsChange(this.exportSettings());
    this._emitStatus(
      this.status,
      this.running || this.simulating
        ? `已校准中心与睁眼基线 (L:${this.eyeCalib.openBlinkL.toFixed(2)} R:${this.eyeCalib.openBlinkR.toFixed(2)})`
        : this.statusText,
      ''
    );
  }

  /**
   * Starts a 1.2s closed-eye peak calibration so glasses wearers get exact personal blink ceilings.
   */
  startClosedEyeCalibration(durationMs = 1200) {
    if (!this.running && !this.simulating) {
      this._emitStatus(this.status, this.statusText, '请先开启摄像头或模拟体验后再进行闭眼校准。');
      return;
    }
    this._closeCalib = {
      active: true,
      endAt: performance.now() + durationMs,
      maxBlinkL: 0,
      maxBlinkR: 0,
      minEarL: 1,
      minEarR: 1,
      frames: 0,
    };
    this.stats.closeCalibActive = true;
    this.stats.closeCalibRemainMs = durationMs;
    this._emitStatus(this.status, '请保持自然闭眼 1.2 秒校准峰值...', '');
  }

  async _ensureMediaPipeBase() {
    if (!this._mpModule) {
      this._mpModule = await import(MP_BUNDLE_URL);
    }
    if (!this._wasmFileset) {
      this._wasmFileset = await this._mpModule.FilesetResolver.forVisionTasks(MP_WASM_URL);
    }
    return this._mpModule;
  }

  async _ensureFaceLandmarker() {
    if (this._faceLandmarker) return this._faceLandmarker;
    const mp = await this._ensureMediaPipeBase();

    const makeOpts = (delegate) => ({
      baseOptions: {
        modelAssetPath: FACE_MODEL_URL,
        delegate,
      },
      runningMode: 'VIDEO',
      numFaces: 1,
      minFaceDetectionConfidence: 0.45,
      minFacePresenceConfidence: 0.45,
      minTrackingConfidence: 0.45,
      outputFaceBlendshapes: true,
      outputFacialTransformationMatrixes: true,
    });

    try {
      this._faceLandmarker = await mp.FaceLandmarker.createFromOptions(
        this._wasmFileset,
        makeOpts('GPU')
      );
      this.delegateUsed = 'GPU';
    } catch (gpuErr) {
      console.warn('[HakimiTracker] FaceLandmarker GPU delegate unavailable, falling back to CPU WASM:', gpuErr);
      this._faceLandmarker = await mp.FaceLandmarker.createFromOptions(
        this._wasmFileset,
        makeOpts('CPU')
      );
      this.delegateUsed = 'CPU';
    }
    return this._faceLandmarker;
  }

  async _ensureGestureRecognizer() {
    if (this._gestureRecognizer) return this._gestureRecognizer;
    const mp = await this._ensureMediaPipeBase();

    const makeOpts = (delegate) => ({
      baseOptions: {
        modelAssetPath: GESTURE_MODEL_URL,
        delegate,
      },
      runningMode: 'VIDEO',
      numHands: 2,
      // Relaxed edge-friendly confidence thresholds for top-mounted monitor cameras
      minHandDetectionConfidence: 0.30,
      minHandPresenceConfidence: 0.32,
      minTrackingConfidence: 0.32,
    });

    try {
      this._gestureRecognizer = await mp.GestureRecognizer.createFromOptions(
        this._wasmFileset,
        makeOpts(this.delegateUsed === 'CPU' ? 'CPU' : 'GPU')
      );
    } catch (gpuErr) {
      console.warn('[HakimiTracker] GestureRecognizer GPU fallback to CPU:', gpuErr);
      this._gestureRecognizer = await mp.GestureRecognizer.createFromOptions(
        this._wasmFileset,
        makeOpts('CPU')
      );
    }
    return this._gestureRecognizer;
  }

  async _ensurePoseLandmarker() {
    if (this._poseLandmarker) return this._poseLandmarker;
    const mp = await this._ensureMediaPipeBase();

    const makeOpts = (delegate) => ({
      baseOptions: {
        modelAssetPath: POSE_MODEL_URL,
        delegate,
      },
      runningMode: 'VIDEO',
      numPoses: 1,
      minPoseDetectionConfidence: 0.40,
      minPosePresenceConfidence: 0.40,
      minTrackingConfidence: 0.40,
      outputSegmentationMasks: false,
    });

    try {
      this._poseLandmarker = await mp.PoseLandmarker.createFromOptions(
        this._wasmFileset,
        makeOpts(this.delegateUsed === 'CPU' ? 'CPU' : 'GPU')
      );
    } catch (gpuErr) {
      console.warn('[HakimiTracker] PoseLandmarker GPU fallback to CPU:', gpuErr);
      this._poseLandmarker = await mp.PoseLandmarker.createFromOptions(
        this._wasmFileset,
        makeOpts('CPU')
      );
    }
    return this._poseLandmarker;
  }

  _buildRunningLabel() {
    const resTag = this._video && this._video.videoWidth ? `${this._video.videoWidth}×${this._video.videoHeight}` : '';
    const detail = `${this.delegateUsed}${resTag ? ' ' + resTag : ''}`;
    if (!this.handTrackingEnabled) return `实时面捕中 (${detail})`;
    return this.poseAssistEnabled
      ? `实时面捕 + 骨架融合双手 (${detail})`
      : `实时面捕 + 双手 (${detail})`;
  }

  async setPoseAssistEnabled(enabled) {
    const want = Boolean(enabled);
    this.poseAssistEnabled = want;
    if (!want) {
      this._latestPoseLms = null;
      this.stats.poseDetected = false;
      this.onSettingsChange(this.exportSettings());
      const nextText = this.running
        ? this._buildRunningLabel()
        : this.simulating
        ? (this.handTrackingEnabled ? '模拟面捕 + 双手演示中' : '模拟面捕演示中')
        : this.statusText;
      this._emitStatus(this.status, nextText, this.errorMessage);
      return;
    }

    this.onSettingsChange(this.exportSettings());
    if (this.running && this.handTrackingEnabled && !this._poseLandmarker) {
      this._poseLoading = true;
      this._emitStatus('loading', '正在加载上半身骨架模型 (1B)，首次启动较慢请稍等...');
      try {
        await this._ensurePoseLandmarker();
        this._poseLoading = false;
        this._emitStatus('running', this._buildRunningLabel());
      } catch (err) {
        this._poseLoading = false;
        this.poseAssistEnabled = false;
        this._emitStatus('running', this._buildRunningLabel(), `骨架模型加载失败: ${err.message}`);
      }
    } else if (this.running) {
      this._emitStatus('running', this._buildRunningLabel());
    } else if (this.simulating) {
      this._emitStatus(
        'simulating',
        this.handTrackingEnabled ? '模拟面捕 + 骨架融合双手演示中' : '模拟面捕演示中'
      );
    } else {
      this._emitStatus(this.status, this.statusText);
    }
  }

  async setHandTrackingEnabled(enabled) {
    const want = Boolean(enabled);
    this.handTrackingEnabled = want;

    if (!want) {
      this._latestHands = [];
      this._latestPoseLms = null;
      this.stats.poseDetected = false;
      for (const s of ['L', 'R']) {
        this._handMem[s].lastOut = null;
        this._handMem[s].lastLms = null;
        this._handMem[s].badge = '';
        this._handMem[s].source = 'none';
      }
      this.stats.handsDetected = 0;
      this.stats.handBadges = { L: '', R: '' };
      this.stats.handSources = { L: '', R: '' };
      this.onHandFrame(null);
      const nextText = this.running
        ? this._buildRunningLabel()
        : this.simulating
        ? '模拟面捕演示中'
        : this.statusText;
      this._emitStatus(this.status, nextText, this.errorMessage);
      return;
    }

    // Lazily load GestureRecognizer (+ PoseLandmarker if Option 1B is enabled) when live camera is active
    const needHand = !this._gestureRecognizer;
    const needPose = this.poseAssistEnabled && !this._poseLandmarker;
    if (this.running && (needHand || needPose)) {
      this._handLoading = needHand;
      this._poseLoading = needPose;
      this._emitStatus(
        'loading',
        needPose
          ? '正在加载双手 21 点 + 骨架模型，首次启动较慢请稍等...'
          : '正在加载双手 21 点模型，首次启动较慢请稍等...'
      );
      try {
        const tasks = [];
        if (needHand) tasks.push(this._ensureGestureRecognizer());
        if (needPose) {
          tasks.push(
            this._ensurePoseLandmarker().catch((pErr) => {
              console.warn('[HakimiTracker] Optional PoseLandmarker load failed:', pErr);
              this.poseAssistEnabled = false;
            })
          );
        }
        await Promise.all(tasks);
        this._handLoading = false;
        this._poseLoading = false;
        this._emitStatus('running', this._buildRunningLabel());
      } catch (err) {
        this._handLoading = false;
        this._poseLoading = false;
        this.handTrackingEnabled = false;
        this._emitStatus('running', this._buildRunningLabel(), `双手模型加载失败: ${err.message}`);
      }
    } else if (this.running) {
      this._emitStatus('running', this._buildRunningLabel());
    } else if (this.simulating) {
      this._emitStatus(
        'simulating',
        this.poseAssistEnabled ? '模拟面捕 + 骨架融合双手演示中' : '模拟面捕 + 双手演示中'
      );
    } else {
      this._emitStatus(this.status, this.statusText);
    }
  }

  async startCamera() {
    this.stop();
    this._emitStatus('loading', '正在加载本地离线面捕模型，首次启动较慢请稍等...');

    // Verify Secure Context & getUserMedia support first
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      this._emitStatus(
        'error',
        '当前环境不支持摄像头 API',
        '请使用 http://localhost:8765 或 HTTPS 打开，或点击下方「模拟面捕体验」。'
      );
      return false;
    }

    try {
      const isPortraitMobile =
        window.innerHeight > window.innerWidth && window.innerWidth <= 900;
      const videoConstraints = isPortraitMobile
        ? {
            width: { ideal: this.wideFOV ? 720 : 480 },
            height: { ideal: this.wideFOV ? 960 : 640 },
            frameRate: { ideal: 30, max: 30 },
          }
        : this.wideFOV
        ? {
            width: { ideal: 1280 },
            height: { ideal: 720 },
            aspectRatio: { ideal: 16 / 9 },
            frameRate: { ideal: 30, max: 30 },
          }
        : {
            width: { ideal: 640 },
            height: { ideal: 480 },
            frameRate: { ideal: 30, max: 30 },
          };
      if (this.selectedDeviceId) {
        videoConstraints.deviceId = { exact: this.selectedDeviceId };
      } else {
        videoConstraints.facingMode = 'user';
      }

      // Load local offline MediaPipe WASM + FaceLandmarker in parallel with webcam permission
      // If constraints or a saved deviceId fail on mobile/unplugged webcam, fall back cleanly
      const openCameraStream = async () => {
        try {
          return await navigator.mediaDevices.getUserMedia({ video: videoConstraints, audio: false });
        } catch (camErr) {
          if (camErr?.name === 'OverconstrainedError' || camErr?.name === 'NotFoundError') {
            this.selectedDeviceId = '';
            return await navigator.mediaDevices.getUserMedia({
              video: { facingMode: 'user' },
              audio: false,
            });
          }
          throw camErr;
        }
      };

      const [stream] = await Promise.all([
        openCameraStream(),
        this._ensureFaceLandmarker(),
      ]);

      // Discover available camera devices (labels unlock after permission is granted)
      try {
        const devices = await navigator.mediaDevices.enumerateDevices();
        this.cameras = devices
          .filter((d) => d.kind === 'videoinput')
          .map((d, idx) => ({
            deviceId: d.deviceId,
            label: d.label || `摄像头 ${idx + 1}`,
          }));
        const activeTrack = stream.getVideoTracks()[0];
        const activeId = activeTrack?.getSettings?.().deviceId;
        if (activeId) this.selectedDeviceId = activeId;
      } catch (_) {
        // ignore enumeration errors
      }

      if (this.handTrackingEnabled) {
        const handTasks = [this._ensureGestureRecognizer()];
        if (this.poseAssistEnabled) {
          handTasks.push(
            this._ensurePoseLandmarker().catch((pErr) => {
              console.warn('[HakimiTracker] Optional PoseLandmarker load failed:', pErr);
              this.poseAssistEnabled = false;
            })
          );
        }
        await Promise.all(handTasks);
      }

      this._stream = stream;
      if (!this._video) {
        this._video = document.createElement('video');
        this._video.muted = true;
        this._video.playsInline = true;
        this._video.autoplay = true;
        this._video.setAttribute('playsinline', '');
        this._video.setAttribute('webkit-playsinline', '');
      }
      this._video.srcObject = stream;
      await this._video.play();

      this.running = true;
      this.simulating = false;
      this._lastVideoTime = -1;
      this._autoCalibSamples = 0;
      this._autoCalibSum = { yaw: 0, pitch: 0, roll: 0, blinkL: 0, blinkR: 0, earL: 0, earR: 0, eyeCount: 0 };
      this._neutralPoseBody.calibrated = false;
      this.filterBank.reset();

      this._emitStatus('running', this._buildRunningLabel());

      const loop = () => {
        if (!this.running) return;
        this._stepLiveVideo();
        this._rafId = requestAnimationFrame(loop);
      };
      this._rafId = requestAnimationFrame(loop);
      return true;
    } catch (err) {
      this._releaseCameraTracks();
      const friendly = this._formatCameraError(err);
      this._emitStatus('error', friendly.title, friendly.detail);
      return false;
    }
  }

  _formatCameraError(err) {
    const name = err?.name || '';
    if (name === 'NotAllowedError' || name === 'PermissionDeniedError') {
      return {
        title: '摄像头权限被拒绝',
        detail: '请在浏览器地址栏允许摄像头访问后重试，或先点击「模拟面捕体验」。',
      };
    }
    if (name === 'NotFoundError' || name === 'DevicesNotFoundError') {
      return {
        title: '未检测到可用摄像头',
        detail: '未找到视频采集设备，可点击「模拟面捕体验」预览 478 点霓虹线框与实时驱动效果。',
      };
    }
    if (name === 'NotReadableError' || name === 'TrackStartError') {
      return {
        title: '摄像头正被其他软件占用',
        detail: '请关闭正在占用摄像头的会议/直播软件后重试。',
      };
    }
    return {
      title: '面捕初始化失败',
      detail: err?.message || String(err),
    };
  }

  _releaseCameraTracks() {
    if (this._stream) {
      for (const track of this._stream.getTracks()) {
        try {
          track.stop();
        } catch (_) {
          // ignore
        }
      }
      this._stream = null;
    }
    if (this._video) {
      try {
        this._video.pause();
      } catch (_) {
        // ignore
      }
      this._video.srcObject = null;
    }
  }

  /**
   * Starts offline procedural demo simulation feeding the exact same solver + 1€ Filter + wireframe renderer.
   */
  async startDemoSimulation(withHands = true) {
    this.stop();
    this.handTrackingEnabled = Boolean(withHands);
    // Optionally preload only the lightweight JS bundle (no WASM/model needed) to get MediaPipe's exact 478 wireframe connections
    try {
      if (!this._mpModule) {
        this._mpModule = await import(MP_BUNDLE_URL);
      }
    } catch (_) {
      // Fallback loops still draw a clean wireframe
    }

    this.simulating = true;
    this.running = false;
    this._demoStartTs = performance.now();
    this.neutralOffset = { yaw: 0, pitch: 0, roll: 0 };
    this._autoCalibSamples = 999;
    this.filterBank.reset();

    this._emitStatus(
      'simulating',
      this.handTrackingEnabled
        ? (this.poseAssistEnabled ? '模拟面捕 + 骨架融合双手演示中' : '模拟面捕 + 双手演示中')
        : '模拟面捕演示中'
    );

    const loop = (now) => {
      if (!this.simulating) return;
      const elapsed = (now - this._demoStartTs) / 1000;
      const demo = buildDemoTrackingFrame(elapsed);
      this.injectSyntheticFrame({
        faceResult: demo.faceResult,
        handResult: this.handTrackingEnabled ? demo.handResult : null,
        poseResult: this.handTrackingEnabled && this.poseAssistEnabled ? demo.poseResult : null,
        timestampMs: now,
      });
      this._rafId = requestAnimationFrame(loop);
    };
    this._rafId = requestAnimationFrame(loop);
  }

  /**
   * Stops live camera or simulation, releases all webcam hardware tracks, and clears tracking overrides.
   */
  stop() {
    this.running = false;
    this.simulating = false;
    if (this._rafId !== null) {
      cancelAnimationFrame(this._rafId);
      this._rafId = null;
    }
    this._releaseCameraTracks();
    this._latestFaceLms = null;
    this._latestHands = [];
    this._latestPoseLms = null;
    this._closeCalib.active = false;
    this.stats.closeCalibActive = false;
    this.stats.closeCalibRemainMs = 0;
    for (const s of ['L', 'R']) {
      this._handMem[s].lastOut = null;
      this._handMem[s].lastLms = null;
      this._handMem[s].badge = '';
      this._handMem[s].source = 'none';
      this._handMem[s].hasPoseOffset = false;
      this._handMem[s].poseOffsetX = 0;
      this._handMem[s].poseOffsetY = 0;
    }
    this.stats.faceDetected = false;
    this.stats.poseDetected = false;
    this.stats.handsDetected = 0;
    this.stats.handBadges = { L: '', R: '' };
    this.stats.handSources = { L: '', R: '' };
    this.stats.winkSide = '';
    this.onFaceFrame(null);
    this.onHandFrame(null);
    this._clearWireframeCanvas();
    this._emitStatus('idle', '未启动');
  }

  _stepLiveVideo() {
    const video = this._video;
    if (!video || video.readyState < 2 || video.videoWidth === 0) return;

    // Only run ML inference when a fresh video frame arrives (saves ~50% GPU vs 60fps loop!)
    if (video.currentTime === this._lastVideoTime) {
      return;
    }
    this._lastVideoTime = video.currentTime;

    const nowMs = performance.now();
    const t0 = nowMs;

    let faceResult = null;
    if (this._faceLandmarker) {
      try {
        faceResult = this._faceLandmarker.detectForVideo(video, nowMs);
      } catch (err) {
        console.warn('[HakimiTracker] FaceLandmarker frame error:', err);
      }
    }

    let handResult = null;
    if (this.handTrackingEnabled && this._gestureRecognizer) {
      try {
        handResult = this._gestureRecognizer.recognizeForVideo(video, nowMs);
      } catch (err) {
        console.warn('[HakimiTracker] GestureRecognizer frame error:', err);
      }
    }

    let poseResult = null;
    if (this.handTrackingEnabled && this.poseAssistEnabled && this._poseLandmarker) {
      try {
        poseResult = this._poseLandmarker.detectForVideo(video, nowMs);
      } catch (err) {
        console.warn('[HakimiTracker] PoseLandmarker frame error:', err);
      }
    }

    this.stats.inferenceMs = performance.now() - t0;
    this._consumeDetections(faceResult, handResult, poseResult, nowMs);
  }

  /**
   * Deterministic injection API for testing/scripting without a physical webcam.
   */
  injectSyntheticFrame({
    faceResult = null,
    handResult = null,
    poseResult = null,
    timestampMs = performance.now(),
  } = {}) {
    const t0 = performance.now();
    this._consumeDetections(faceResult, handResult, poseResult, timestampMs);
    this.stats.inferenceMs = performance.now() - t0;
  }

  _consumeDetections(faceResult, handResult, poseResult, nowMs) {
    const timeSec = nowMs / 1000;

    // 0. Option 1B Pose upper-body extraction (runs first so face body-lean & hand fusion both share it!)
    const poseUpper =
      this.handTrackingEnabled && this.poseAssistEnabled && poseResult
        ? this._extractPoseUpperBody(poseResult, nowMs)
        : null;
    if (!poseUpper) {
      this._latestPoseLms = null;
      this.stats.poseDetected = false;
    }

    // 1. Face processing
    if (faceResult && faceResult.faceLandmarks && faceResult.faceLandmarks.length > 0) {
      const faceParams = this._processFaceResult(faceResult, timeSec, nowMs, poseUpper);
      this.stats.faceDetected = true;
      this.onFaceFrame(faceParams);
    } else {
      this._latestFaceLms = null;
      this.stats.faceDetected = false;
    }

    // 2. Hybrid Hand + Pose processing
    if (this.handTrackingEnabled) {
      const handOut = this._processHandResult(handResult, poseUpper, timeSec, nowMs);
      this.onHandFrame(handOut);
    }

    // 3. Render bottom-left neon FACE WIREFRAME + upper-body pose + dual hand skeleton HUD
    this._renderWireframe();
  }

  _processFaceResult(faceResult, timeSec, nowMs, poseUpper = null) {
    const lms = faceResult.faceLandmarks[0];
    this._latestFaceLms = lms;

    // Cache live face center & width for distance-invariant hand-to-body mapping
    const leftEye = lms[33];
    const rightEye = lms[263];
    const nose = lms[1];
    if (leftEye && rightEye && nose) {
      const rawCx = (leftEye.x + rightEye.x) * 0.5;
      const rawCy = (leftEye.y + rightEye.y) * 0.5;
      const eyeDist = Math.hypot(rightEye.x - leftEye.x, rightEye.y - leftEye.y);
      this._lastFaceAnchor = {
        cx: this.mirror ? 1 - rawCx : rawCx,
        cy: rawCy,
        scale: clamp(eyeDist * 2.6, 0.14, 0.48),
        seenAt: nowMs,
      };
      this.stats.faceCy = rawCy;
    }

    // 1) Head Yaw / Pitch / Roll from 4x4 matrix (fallback to landmarks if absent)
    const mat = faceResult.facialTransformationMatrixes?.[0];
    const euler = extractHeadEulerFromMatrix(mat) || extractHeadEulerFromLandmarks(lms);
    this._lastRawEuler = euler;

    // 2) Read MediaPipe's 52 ARKit-compatible Face Blendshapes + Geometric EAR early
    //    so auto-calibration and two-state closed-eye calibration both share exact raw values!
    const bs = Object.create(null);
    const cats = faceResult.faceBlendshapes?.[0]?.categories;
    if (cats) {
      for (let i = 0; i < cats.length; i++) {
        bs[cats[i].categoryName] = cats[i].score;
      }
    }
    const g = (name) => bs[name] || 0;

    const blinkScreenL = this.mirror ? g('eyeBlinkLeft') : g('eyeBlinkRight');
    const blinkScreenR = this.mirror ? g('eyeBlinkRight') : g('eyeBlinkLeft');
    const wideScreenL = this.mirror ? g('eyeWideLeft') : g('eyeWideRight');
    const wideScreenR = this.mirror ? g('eyeWideRight') : g('eyeWideLeft');

    const videoAspect =
      this._video && this._video.videoWidth && this._video.videoHeight
        ? this._video.videoWidth / this._video.videoHeight
        : 16 / 9;
    const earObj = computeEyeAspectRatios(lms, videoAspect);
    const earScreenL = earObj ? (this.mirror ? earObj.earSubjectL : earObj.earSubjectR) : 0;
    const earScreenR = earObj ? (this.mirror ? earObj.earSubjectR : earObj.earSubjectL) : 0;

    this._lastRawEyes = {
      blinkL: blinkScreenL,
      blinkR: blinkScreenR,
      earL: earScreenL,
      earR: earScreenR,
    };
    this.stats.rawBlinkL = blinkScreenL;
    this.stats.rawBlinkR = blinkScreenR;

    // Auto neutral pose + resting open-eye baseline over first 12 valid frames
    // (Wider ±36° pitch window cleanly zeroes out top-bezel monitor webcams!)
    if (this._autoCalibSamples < 12) {
      this._autoCalibSum.yaw += euler.yaw;
      this._autoCalibSum.pitch += euler.pitch;
      this._autoCalibSum.roll += euler.roll;
      if (blinkScreenL < 0.55 && blinkScreenR < 0.55) {
        this._autoCalibSum.blinkL += blinkScreenL;
        this._autoCalibSum.blinkR += blinkScreenR;
        if (earScreenL > 0.08 && earScreenR > 0.08) {
          this._autoCalibSum.earL += earScreenL;
          this._autoCalibSum.earR += earScreenR;
        }
        this._autoCalibSum.eyeCount++;
      }
      this._autoCalibSamples++;
      if (this._autoCalibSamples === 12) {
        this.neutralOffset = {
          yaw: clamp(this._autoCalibSum.yaw / 12, -25, 25),
          pitch: clamp(this._autoCalibSum.pitch / 12, -36, 36),
          roll: clamp(this._autoCalibSum.roll / 12, -18, 18),
        };
        if (this._autoCalibSum.eyeCount >= 4 && !this.eyeCalib.calibratedOpen) {
          const n = this._autoCalibSum.eyeCount;
          this.eyeCalib.openBlinkL = clamp(this._autoCalibSum.blinkL / n, 0.02, 0.50);
          this.eyeCalib.openBlinkR = clamp(this._autoCalibSum.blinkR / n, 0.02, 0.50);
          if (this._autoCalibSum.earL > 0) {
            this.eyeCalib.openEarL = clamp(this._autoCalibSum.earL / n, 0.12, 0.50);
            this.eyeCalib.openEarR = clamp(this._autoCalibSum.earR / n, 0.12, 0.50);
          }
          this.stats.openBaseL = this.eyeCalib.openBlinkL;
          this.stats.openBaseR = this.eyeCalib.openBlinkR;
        }
      }
    }

    // Active 1.2s Closed-Eye Peak Calibration window (for glasses wearers!)
    if (this._closeCalib.active) {
      this._closeCalib.maxBlinkL = Math.max(this._closeCalib.maxBlinkL, blinkScreenL);
      this._closeCalib.maxBlinkR = Math.max(this._closeCalib.maxBlinkR, blinkScreenR);
      if (earScreenL > 0.01) this._closeCalib.minEarL = Math.min(this._closeCalib.minEarL, earScreenL);
      if (earScreenR > 0.01) this._closeCalib.minEarR = Math.min(this._closeCalib.minEarR, earScreenR);
      this._closeCalib.frames++;
      const remain = Math.max(0, this._closeCalib.endAt - nowMs);
      this.stats.closeCalibRemainMs = remain;
      if (remain <= 0) {
        this._closeCalib.active = false;
        this.stats.closeCalibActive = false;
        this.stats.closeCalibRemainMs = 0;
        const cL = Math.max(this.eyeCalib.openBlinkL + 0.15, this._closeCalib.maxBlinkL);
        const cR = Math.max(this.eyeCalib.openBlinkR + 0.15, this._closeCalib.maxBlinkR);
        this.eyeCalib.closeBlinkL = clamp(cL, 0.25, 0.96);
        this.eyeCalib.closeBlinkR = clamp(cR, 0.25, 0.96);
        if (this._closeCalib.minEarL < 0.9) {
          this.eyeCalib.closeEarL = Math.min(this.eyeCalib.openEarL - 0.05, this._closeCalib.minEarL);
        }
        if (this._closeCalib.minEarR < 0.9) {
          this.eyeCalib.closeEarR = Math.min(this.eyeCalib.openEarR - 0.05, this._closeCalib.minEarR);
        }
        this.eyeCalib.calibratedClose = true;
        this.stats.closePeakL = this.eyeCalib.closeBlinkL;
        this.stats.closePeakR = this.eyeCalib.closeBlinkR;
        this.onSettingsChange(this.exportSettings());
        this._emitStatus(
          this.status,
          `✅ 闭眼校准完成 (L:${this.eyeCalib.closeBlinkL.toFixed(2)} R:${this.eyeCalib.closeBlinkR.toFixed(2)})`,
          ''
        );
      }
    }

    const mirrorSign = this.mirror ? -1 : 1;
    const sens = this.sensitivity;

    // Mirror conventions verified against studio/js/rig.js:
    //   angleX > 0: face looks toward viewer's RIGHT
    //   angleY > 0: face looks UP
    //   angleZ > 0: top of head tilts CLOCKWISE (to viewer's RIGHT)
    const rawAngleX = (euler.yaw - this.neutralOffset.yaw) * mirrorSign * 1.12 * sens;
    const rawAngleY = (euler.pitch - this.neutralOffset.pitch) * 1.18 * sens;
    const rawAngleZ = (euler.roll - this.neutralOffset.roll) * (this.mirror ? 1 : -1) * 1.02 * sens;

    const angleX = clamp(this.filterBank.filter('face:angleX', rawAngleX, timeSec), -30, 30);
    const angleY = clamp(this.filterBank.filter('face:angleY', rawAngleY, timeSec), -30, 30);
    const angleZ = clamp(this.filterBank.filter('face:angleZ', rawAngleZ, timeSec), -30, 30);

    // Subtle body follow: head yaw + lean in camera frame (+ Option 1B Pose true shoulder tilt/lean!)
    const screenShiftX = clamp((this._lastFaceAnchor.cx - 0.5) * 2, -1, 1);
    let rawBodyX = angleX * 0.28 + screenShiftX * 7.5 * sens;
    let rawBodyZ = angleZ * 0.24 + screenShiftX * 3.0;
    if (poseUpper && poseUpper.bodyValid) {
      const poseShiftX = clamp((poseUpper.shiftX - this._neutralPoseBody.shiftX) * 2.2, -1, 1);
      const poseRoll = clamp(poseUpper.rollDeg - this._neutralPoseBody.rollDeg, -14, 14);
      const poseBodyX = angleX * 0.18 + poseShiftX * 11.5 * sens;
      const poseBodyZ = poseRoll * 0.85 + poseShiftX * 2.5;
      rawBodyX = rawBodyX * 0.35 + poseBodyX * 0.65;
      rawBodyZ = rawBodyZ * 0.35 + poseBodyZ * 0.65;
    }
    const bodyAngleX = clamp(this.filterBank.filter('face:bodyX', rawBodyX, timeSec, 0.7), -15, 15);
    const bodyAngleZ = clamp(this.filterBank.filter('face:bodyZ', rawBodyZ, timeSec, 0.7), -12, 12);

    // 3) Stage 4.1 Dual-Source Glasses-Resilient Eye Openness (ARKit Blendshape + Geometric EAR)
    const computeClosed = (rawBlink, rawEar, openB, closeB, openE, closeE) => {
      const defaultSpanB = this.glassesMode ? 0.30 : 0.48;
      const spanB = closeB !== null ? Math.max(0.14, closeB - openB) : defaultSpanB;
      const bsNorm = clamp((rawBlink - openB) / spanB, 0, 1.35);

      let combined = bsNorm;
      if (rawEar > 0.01 && openE > 0.05) {
        const spanE =
          closeE !== null
            ? Math.max(0.05, openE - closeE)
            : openE * (this.glassesMode ? 0.42 : 0.55);
        const earNorm = clamp((openE - rawEar) / spanE, 0, 1.35);
        if (this.glassesMode) {
          combined = bsNorm * 0.62 + earNorm * 0.38;
          const hi = Math.max(bsNorm, earNorm);
          const lo = Math.min(bsNorm, earNorm);
          if (hi > 0.72 && lo > 0.24) {
            combined = Math.max(combined, hi * 0.88);
          }
        } else {
          combined = bsNorm * 0.82 + earNorm * 0.18;
        }
      }
      return smoothstep(0.08, 0.88, combined * this.blinkSensitivity);
    };

    let closedL = computeClosed(
      blinkScreenL,
      earScreenL,
      this.eyeCalib.openBlinkL,
      this.eyeCalib.closeBlinkL,
      this.eyeCalib.openEarL,
      this.eyeCalib.closeEarL
    );
    let closedR = computeClosed(
      blinkScreenR,
      earScreenR,
      this.eyeCalib.openBlinkR,
      this.eyeCalib.closeBlinkR,
      this.eyeCalib.openEarR,
      this.eyeCalib.closeEarR
    );

    // Stage 4.2 Three-Regime Wink-Aware Eye Solver:
    //   1) Resting Open Anti-Glare (suppresses faint single-lens reflection flicker when both eyes are open)
    //   2) Deliberate Wink Separation + Sympathetic Squint Cancellation (keeps the open eye crisp & wide!)
    //   3) Smooth Symmetric Blink Sync (no hard cliff; only syncs when L/R diff is genuinely small)
    const rawHi = Math.max(closedL, closedR);
    const rawLo = Math.min(closedL, closedR);
    const rawDiff = rawHi - rawLo;
    let winkWeight = 0;
    let openSparkleL = 0;
    let openSparkleR = 0;

    if (this.linkedBlink && rawLo < 0.14 && rawHi < 0.36) {
      // Regime 1: Resting open anti-glare suppression
      closedL = rawLo;
      closedR = rawLo;
      this.stats.winkSide = '';
    } else {
      // Regime 2: Wink intent detection & sympathetic squint cancellation
      const prof = WINK_ASSIST_PROFILES[this.winkAssist];
      if (prof) {
        const hiGate = smoothstep(prof.hiStart, prof.hiFull, rawHi);
        const diffGate = smoothstep(prof.diffStart, prof.diffFull, rawDiff);
        // If BOTH eyes are heavily closed (>0.58..0.86), smoothly taper off Wink so double-blinks stay clean
        const loGate = 1.0 - smoothstep(0.58, 0.86, rawLo);
        winkWeight = hiGate * diffGate * loGate;

        if (winkWeight > 0.005) {
          const leftIsClosed = closedL >= closedR;
          const boostedHi = clamp(rawHi + winkWeight * prof.closeBoost * (1.0 - rawHi * 0.5), 0, 1);
          const cleanedLo = rawLo * (1.0 - winkWeight * prof.cancelStrength);
          if (leftIsClosed) {
            closedL = boostedHi;
            closedR = cleanedLo;
            openSparkleR = winkWeight * prof.openSparkle;
          } else {
            closedR = boostedHi;
            closedL = cleanedLo;
            openSparkleL = winkWeight * prof.openSparkle;
          }
        }
      }

      // Regime 3: Smooth symmetric blink sync (attenuates continuously as Wink or L/R diff rises)
      if (this.linkedBlink) {
        const syncWeight = (1.0 - smoothstep(0.12, 0.26, rawDiff)) * (1.0 - winkWeight);
        if (syncWeight > 0.005) {
          const synced =
            Math.max(closedL, closedR) * 0.65 + (closedL + closedR) * 0.175;
          closedL = closedL + (synced - closedL) * syncWeight;
          closedR = closedR + (synced - closedR) * syncWeight;
        }
      }

      this.stats.winkSide = winkWeight > 0.36 ? (closedL >= closedR ? 'L' : 'R') : '';
    }

    const targetOpenL = clamp(1.0 - closedL + wideScreenL * 0.14 + openSparkleL, 0, 1.15);
    const targetOpenR = clamp(1.0 - closedR + wideScreenR * 0.14 + openSparkleR, 0, 1.15);

    // Fast cutoff scale (1.65x) for blinks so quick blinks feel crisp
    const eyeOpenL = this.filterBank.filter('face:eyeL', targetOpenL, timeSec, 1.65);
    const eyeOpenR = this.filterBank.filter('face:eyeR', targetOpenR, timeSec, 1.65);

    const smileAvg = (g('mouthSmileLeft') + g('mouthSmileRight')) * 0.5;
    const squintAvg = (g('eyeSquintLeft') + g('eyeSquintRight') + g('cheekSquintLeft') + g('cheekSquintRight')) * 0.25;
    const rawEyeSmile = clamp(squintAvg * (this.glassesMode ? 0.65 : 0.95) + smileAvg * 0.48, 0, 1);
    const eyeSmile = this.filterBank.filter('face:eyeSmile', rawEyeSmile, timeSec);

    // Gaze (ARKit eyeLookIn / eyeLookOut / eyeLookUp / eyeLookDown)
    // In Glasses Mode: attenuate noisy glare-jittered iris gaze & mix natural head-direction gaze!
    const subjectLookRight = (g('eyeLookOutRight') + g('eyeLookInLeft')) * 0.5;
    const subjectLookLeft = (g('eyeLookOutLeft') + g('eyeLookInRight')) * 0.5;
    const subjectLookUp = (g('eyeLookUpLeft') + g('eyeLookUpRight')) * 0.5;
    const subjectLookDown = (g('eyeLookDownLeft') + g('eyeLookDownRight')) * 0.5;

    let rawGazeX = (subjectLookRight - subjectLookLeft) * (this.mirror ? 1 : -1) * 1.65;
    let rawGazeY = (subjectLookUp - subjectLookDown) * 1.65;
    if (this.glassesMode) {
      const deadzone = (v, d) => (Math.abs(v) < d ? 0 : (Math.abs(v) - d) * Math.sign(v));
      rawGazeX = deadzone(rawGazeX, 0.10) * 0.65 + (angleX / 30) * 0.45;
      rawGazeY = deadzone(rawGazeY, 0.10) * 0.65 + (angleY / 30) * 0.35;
    }
    const gazeCutoff = this.glassesMode ? 0.85 : 1.35;
    const eyeBallX = clamp(this.filterBank.filter('face:gazeX', rawGazeX, timeSec, gazeCutoff), -1, 1);
    const eyeBallY = clamp(this.filterBank.filter('face:gazeY', rawGazeY, timeSec, gazeCutoff), -1, 1);

    // Throttled telemetry emission (~8Hz) so the live raw eye debug strip updates smoothly
    if (nowMs - this._lastTelemetryEmitMs > 125) {
      this._lastTelemetryEmitMs = nowMs;
      this._emitStatus(this.status, this.statusText, this.errorMessage);
    }

    // Eyebrows
    const browUpL = this.mirror ? g('browOuterUpLeft') : g('browOuterUpRight');
    const browUpR = this.mirror ? g('browOuterUpRight') : g('browOuterUpLeft');
    const browDownL = this.mirror ? g('browDownLeft') : g('browDownRight');
    const browDownR = this.mirror ? g('browDownRight') : g('browDownLeft');
    const browInner = g('browInnerUp');

    const rawBrowLY = clamp(browUpL * 1.1 + browInner * 0.65 - browDownL * 1.2, -1, 1);
    const rawBrowRY = clamp(browUpR * 1.1 + browInner * 0.65 - browDownR * 1.2, -1, 1);
    const rawBrowAngle = clamp(browInner * 0.85 - (browDownL + browDownR) * 0.65 + smileAvg * 0.25, -1, 1);

    const browLY = this.filterBank.filter('face:browLY', rawBrowLY, timeSec);
    const browRY = this.filterBank.filter('face:browRY', rawBrowRY, timeSec);
    const browAngle = this.filterBank.filter('face:browAng', rawBrowAngle, timeSec);

    // Mouth Open & Form (with noise floor so closed lips stay cleanly closed)
    const jaw = g('jawOpen');
    const rawMouthOpen = clamp(smoothstep(0.04, 0.56, jaw), 0, 1);
    const frownAvg = (g('mouthFrownLeft') + g('mouthFrownRight')) * 0.5;
    const pucker = g('mouthPucker');
    const funnel = g('mouthFunnel');
    const rawMouthForm = clamp(smileAvg * 1.35 - frownAvg * 0.9 - pucker * 0.75 - funnel * 0.45, -1, 1);

    const mouthOpen = this.filterBank.filter('face:mouthOpen', rawMouthOpen, timeSec, 1.55);
    const mouthForm = this.filterBank.filter('face:mouthForm', rawMouthForm, timeSec, 1.2);

    // Cute live anime couplings: big smile or surprised brows perk cat ears & soften blush!
    const earMood = clamp(
      this.filterBank.filter('face:earMood', smileAvg * 0.45 + browInner * 0.55 - (browDownL + browDownR) * 0.6, timeSec, 0.8),
      -1,
      1
    );
    const cheekBlush = clamp(smileAvg * 0.6, 0, 0.75);

    return {
      angleX,
      angleY,
      angleZ,
      bodyAngleX,
      bodyAngleZ,
      eyeOpenL,
      eyeOpenR,
      eyeSmile,
      eyeBallX,
      eyeBallY,
      browLY,
      browRY,
      browAngle,
      mouthOpen,
      mouthForm,
      earMood,
      cheekBlush,
    };
  }

  /**
   * Shared distance-invariant camera-to-canvas point mapper (1152x1536 Hakimi coordinates).
   * Used identically by both GestureRecognizer and PoseLandmarker so Pose<->Hand handoff has ZERO jump!
   */
  _mapCameraPointToCanvas(mx, my, refCx, refCy, refScale, side, clampReach = true) {
    const relX = (mx - refCx) / refScale;
    const relY = (my - refCy) / refScale;

    // Stage 4.1 High-Mounted Monitor Camera Compensation:
    // When face sits low in frame (refCy > 0.50), lower margin below chin is tight -> boost vertical lift!
    const lowFaceBoost = clamp((refCy - 0.50) * 300, 0, 110);
    const gain = this.handRangeGain;

    // Hakimi's face center is (576, 234), shoulders at (485/667, 380), resting wrists at (346/806, 712)
    let targetX = LANDMARKS.faceCenter.x + relX * 215 * gain;
    let targetY = LANDMARKS.faceCenter.y + relY * 225 * gain + 155 - this.handLiftOffset - lowFaceBoost;

    if (clampReach) {
      const sh = side === 'L' ? LANDMARKS.shoulderL : LANDMARKS.shoulderR;
      const maxReach = 345;
      const dx = targetX - sh.x;
      const dy = targetY - sh.y;
      const dist = Math.hypot(dx, dy);
      if (dist > maxReach) {
        targetX = sh.x + (dx / dist) * maxReach;
        targetY = sh.y + (dy / dist) * maxReach;
      }
      targetX = clamp(targetX, 110, 1042);
      targetY = clamp(targetY, 130, 890);
    }
    return { x: targetX, y: targetY };
  }

  /**
   * Stage 4.2 Option 1B: Extracts screen-aligned upper-body shoulders, elbows, wrists,
   * and aspect-ratio-corrected 2D arm bone angles from MediaPipe PoseLandmarker.
   */
  _extractPoseUpperBody(poseResult, nowMs) {
    const plms = poseResult?.landmarks?.[0];
    if (!plms || plms.length < 17) return null;

    this._latestPoseLms = plms;
    this.stats.poseDetected = true;

    const aspect =
      this._video && this._video.videoWidth && this._video.videoHeight
        ? this._video.videoWidth / this._video.videoHeight
        : 16 / 9;

    const readPt = (idx) => {
      const p = plms[idx];
      if (!p) return null;
      return {
        x: p.x,
        y: p.y,
        mx: this.mirror ? 1 - p.x : p.x,
        vis: typeof p.visibility === 'number' ? p.visibility : 1.0,
      };
    };

    // In mirror mode: subject's anatomical LEFT (11,13,15,19) maps to screen LEFT ('L').
    // Without mirror: subject's anatomical RIGHT (12,14,16,20) maps to screen LEFT ('L').
    const idxMap = this.mirror
      ? { L: [11, 13, 15, 19], R: [12, 14, 16, 20] }
      : { L: [12, 14, 16, 20], R: [11, 13, 15, 19] };

    const arms = {};
    for (const side of ['L', 'R']) {
      const [iSh, iEl, iWr, iIx] = idxMap[side];
      const sh = readPt(iSh);
      const el = readPt(iEl);
      const wr = readPt(iWr);
      const ix = readPt(iIx);
      if (!sh || !el || !wr) continue;

      const elbowValid = sh.vis >= 0.45 && el.vis >= 0.38 && el.y <= 1.08;
      const wristInFrame =
        wr.vis >= 0.42 &&
        wr.x >= -0.05 &&
        wr.x <= 1.05 &&
        wr.y >= -0.05 &&
        wr.y <= 1.06;

      const upperLen = Math.hypot((el.mx - sh.mx) * aspect, el.y - sh.y);
      const foreLen = Math.hypot((wr.mx - el.mx) * aspect, wr.y - el.y);
      const poseUpperRad =
        elbowValid && upperLen > 0.025
          ? Math.atan2(el.y - sh.y, (el.mx - sh.mx) * aspect)
          : null;
      const poseForearmRad =
        elbowValid && wristInFrame && foreLen > 0.025
          ? Math.atan2(wr.y - el.y, (wr.mx - el.mx) * aspect)
          : null;

      arms[side] = {
        sh,
        el,
        wr,
        ix,
        elbowValid,
        wristInFrame,
        elbowConf: Math.min(sh.vis, el.vis),
        poseUpperRad,
        poseForearmRad,
      };
    }

    let bodyValid = false;
    let rollDeg = 0;
    let shiftX = 0.5;
    if (arms.L && arms.R && arms.L.sh.vis >= 0.50 && arms.R.sh.vis >= 0.50) {
      const shL = arms.L.sh;
      const shR = arms.R.sh;
      const dxSh = (shR.mx - shL.mx) * aspect;
      if (dxSh > 0.08) {
        rollDeg = Math.atan2(shR.y - shL.y, dxSh) * RAD2DEG;
        shiftX = (shL.mx + shR.mx) * 0.5;
        bodyValid = true;
        this._lastPoseBody = { rollDeg, shiftX, seenAt: nowMs };
        if (!this._neutralPoseBody.calibrated) {
          this._neutralPoseBody = { rollDeg, shiftX, calibrated: true };
        }
      }
    }

    return { arms, bodyValid, rollDeg, shiftX, aspect };
  }

  _processHandResult(handResult, poseUpper, timeSec, nowMs) {
    const out = {};
    const renderedHands = [];
    const handBySide = { L: null, R: null };
    const activeSides = new Set();
    let rawHandsCount = 0;

    const anchorFresh = nowMs - this._lastFaceAnchor.seenAt < 1500;
    const refCx = anchorFresh ? this._lastFaceAnchor.cx : 0.5;
    const refCy = anchorFresh ? this._lastFaceAnchor.cy : 0.44;
    const refScale = anchorFresh ? this._lastFaceAnchor.scale : 0.26;
    const aspect =
      poseUpper?.aspect ||
      (this._video && this._video.videoWidth && this._video.videoHeight
        ? this._video.videoWidth / this._video.videoHeight
        : 16 / 9);

    const lmList = handResult?.landmarks || [];
    const wlmList = handResult?.worldLandmarks || [];
    const handedList = handResult?.handedness || [];
    const gestureList = handResult?.gestures || [];

    // Collect GestureRecognizer detections indexed cleanly by character screen side ('L' | 'R')
    for (let i = 0; i < lmList.length; i++) {
      const lms = lmList[i];
      const wlms = wlmList[i] || lms;
      if (!lms || lms.length < 21) continue;

      const rawLabel = handedList[i]?.[0]?.categoryName || handedList[i]?.[0]?.displayName || '';
      const wrist = lms[0];
      const mx = this.mirror ? 1 - wrist.x : wrist.x;
      const my = wrist.y;

      let side;
      if (rawLabel === 'Left' || rawLabel === 'Right') {
        const isSubjectRight = rawLabel === 'Right';
        side = this.mirror ? (isSubjectRight ? 'R' : 'L') : (isSubjectRight ? 'L' : 'R');
      } else {
        side = mx < 0.5 ? 'L' : 'R';
      }
      if (handBySide[side]) {
        side = side === 'L' ? 'R' : 'L';
      }
      handBySide[side] = {
        lms,
        wlms,
        rawLabel,
        mx,
        my,
        topMpGesture: gestureList[i]?.[0] || null,
      };
      rawHandsCount++;
    }

    const wrapRad = (a) => {
      while (a > Math.PI) a -= Math.PI * 2;
      while (a < -Math.PI) a += Math.PI * 2;
      return a;
    };

    const buildPoseHint = (side, poseArm, isPoseTakeover, handDet) => {
      if (!poseArm || !poseArm.elbowValid) return null;
      const elCanvas = this._mapCameraPointToCanvas(
        poseArm.el.mx,
        poseArm.el.y,
        refCx,
        refCy,
        refScale,
        side,
        false
      );
      const felX = this.filterBank.filter(`pose:${side}:elx`, elCanvas.x, timeSec, 1.0);
      const felY = this.filterBank.filter(`pose:${side}:ely`, elCanvas.y, timeSec, 1.0);

      let wristDeg;
      const sign = side === 'L' ? 1 : -1;
      if (handDet && poseArm.poseForearmRad !== null) {
        const midMcp = handDet.lms[9];
        if (midMcp) {
          const midMx = this.mirror ? 1 - midMcp.x : midMcp.x;
          const handAxis = Math.atan2(midMcp.y - handDet.my, (midMx - handDet.mx) * aspect);
          const relW = wrapRad(handAxis - poseArm.poseForearmRad) * sign * RAD2DEG;
          wristDeg = clamp(this.filterBank.filter(`hand:${side}:wdeg`, relW * 0.65, timeSec, 1.25), -32, 32);
        }
      }

      return {
        elbowX: felX,
        elbowY: felY,
        elbowConf: poseArm.elbowConf,
        poseUpperRad: poseArm.poseUpperRad,
        poseForearmRad: poseArm.poseForearmRad,
        fkBlend: isPoseTakeover ? 0.34 : 0.20,
        wristDeg,
      };
    };

    // Process each arm with Priority 1: Hand+Pose Hybrid -> Priority 2: Pose Takeover -> Priority 3: 420ms Hold
    for (const side of ['L', 'R']) {
      const mem = this._handMem[side];
      const handDet = handBySide[side];
      const poseArm = poseUpper?.arms?.[side] || null;

      if (handDet) {
        // Priority 1: GestureRecognizer sees the hand!
        // Calibrate tiny Pose-to-Hand wrist offset so any future Pose takeover has ZERO coordinate pop.
        if (poseArm && poseArm.wristInFrame) {
          const dOffX = clamp(handDet.mx - poseArm.wr.mx, -0.09, 0.09);
          const dOffY = clamp(handDet.my - poseArm.wr.y, -0.09, 0.09);
          if (!mem.hasPoseOffset) {
            mem.poseOffsetX = dOffX;
            mem.poseOffsetY = dOffY;
            mem.hasPoseOffset = true;
          } else {
            mem.poseOffsetX = mem.poseOffsetX * 0.78 + dOffX * 0.22;
            mem.poseOffsetY = mem.poseOffsetY * 0.78 + dOffY * 0.22;
          }
        }

        const mapped = this._mapCameraPointToCanvas(handDet.mx, handDet.my, refCx, refCy, refScale, side, true);
        const fx = this.filterBank.filter(`hand:${side}:x`, mapped.x, timeSec, 1.15);
        const fy = this.filterBank.filter(`hand:${side}:y`, mapped.y, timeSec, 1.15);

        // Compute view-angle-invariant 3D 5-finger curl & spread from worldLandmarks
        const rawFingers = this._solve3DFingers(handDet.wlms, handDet.rawLabel || (side === 'R' ? 'Right' : 'Left'));
        const smoothFingers = {};
        for (const fk of FINGER_KEYS) {
          smoothFingers[fk] = clamp(
            this.filterBank.filter(`hand:${side}:f:${fk}`, rawFingers[fk], timeSec, 1.45),
            0,
            1
          );
        }
        smoothFingers.spread = clamp(
          this.filterBank.filter(`hand:${side}:spread`, rawFingers.spread, timeSec, 1.1),
          -0.45,
          1.0
        );

        // Palm vs Back facing with hysteresis to prevent edge-on flicker
        if (rawFingers.palmScore > 0.16) mem.facing = 'palm';
        else if (rawFingers.palmScore < -0.16) mem.facing = 'back';

        // Auto hand-sign classification (MediaPipe trained GestureRecognizer + geometric OK / Three / CatPaw)
        const detectedSign = this._classifyHandSign(handDet.topMpGesture, smoothFingers, handDet.wlms);
        mem.spriteHistory.push(detectedSign);
        if (mem.spriteHistory.length > 5) mem.spriteHistory.shift();
        const counts = Object.create(null);
        let bestSign = mem.stableSign;
        let bestCount = 0;
        for (const s of mem.spriteHistory) {
          counts[s] = (counts[s] || 0) + 1;
          if (counts[s] > bestCount) {
            bestCount = counts[s];
            bestSign = s;
          }
        }
        if (bestCount >= 3) mem.stableSign = bestSign;
        mem.lastSeen = nowMs;
        mem.lastHandSeen = nowMs;

        const poseHint = buildPoseHint(side, poseArm, false, handDet);
        mem.source = poseHint ? 'hybrid' : 'hand';

        const facingLabel = mem.facing === 'palm' ? '✋ 掌心' : '🤚 手背';
        mem.badge =
          this.handTrackMode === 'sprite'
            ? (SPRITE_BADGE_LABELS[mem.stableSign] || mem.stableSign)
            : facingLabel;

        if (this.handTrackMode === 'sprite') {
          out[side] = { x: fx, y: fy, sign: mem.stableSign, poseHint };
        } else {
          out[side] = { x: fx, y: fy, fingers: smoothFingers, facing: mem.facing, poseHint };
        }

        mem.lastOut = out[side];
        mem.lastLms = handDet.lms;
        activeSides.add(side);
        renderedHands.push({ side, lms: handDet.lms, badge: mem.badge, ghost: false });
        this.stats.handBadges[side] = mem.badge;
        this.stats.handSources[side] = mem.source;
      } else if (poseArm && poseArm.wristInFrame) {
        // Priority 2 (Option 1B): Seamless PoseLandmarker Arm Takeover when hand is sideways/blurred/clipped!
        // Gently decay saved Pose-to-Hand offset so arms stay centered if hand remains absent long
        mem.poseOffsetX *= 0.96;
        mem.poseOffsetY *= 0.96;
        const pMx = poseArm.wr.mx + (mem.hasPoseOffset ? mem.poseOffsetX : 0);
        const pMy = poseArm.wr.y + (mem.hasPoseOffset ? mem.poseOffsetY : 0);

        const mapped = this._mapCameraPointToCanvas(pMx, pMy, refCx, refCy, refScale, side, true);
        const fx = this.filterBank.filter(`hand:${side}:x`, mapped.x, timeSec, 1.05);
        const fy = this.filterBank.filter(`hand:${side}:y`, mapped.y, timeSec, 1.05);
        const poseHint = buildPoseHint(side, poseArm, true, null);

        mem.lastSeen = nowMs;
        mem.source = 'pose';
        mem.badge = '🦴 骨架接管';

        // Gently relax previous finger curls toward natural open/soft curve after ~350ms without Hand21
        const handDropMs = nowMs - mem.lastHandSeen;
        if (this.handTrackMode === 'sprite') {
          const sign = handDropMs < 900 ? mem.stableSign : 'relaxed';
          out[side] = { x: fx, y: fy, sign, poseHint };
        } else {
          const relaxT = smoothstep(350, 1400, handDropMs);
          const prevF = mem.lastOut?.fingers;
          const softFingers = {};
          for (const fk of FINGER_KEYS) {
            const base = prevF && typeof prevF[fk] === 'number' ? prevF[fk] : 0.16;
            softFingers[fk] = base + (0.16 - base) * relaxT;
          }
          const baseSp = prevF && typeof prevF.spread === 'number' ? prevF.spread : 0.08;
          softFingers.spread = baseSp + (0.08 - baseSp) * relaxT;
          out[side] = { x: fx, y: fy, fingers: softFingers, facing: mem.facing, poseHint };
        }

        mem.lastOut = out[side];
        activeSides.add(side);
        this.stats.handBadges[side] = mem.badge;
        this.stats.handSources[side] = 'pose';
      } else {
        // Priority 3: 420ms Anti-Drop Hold + 420..820ms Soft Return
        const elapsed = nowMs - mem.lastSeen;
        if (mem.lastOut && elapsed <= 420) {
          out[side] = mem.lastOut;
          activeSides.add(side);
          if (mem.lastLms && nowMs - mem.lastHandSeen <= 420) {
            renderedHands.push({ side, lms: mem.lastLms, badge: mem.badge, ghost: true });
          }
          this.stats.handBadges[side] = mem.badge;
          this.stats.handSources[side] = 'hold';
        } else if (mem.lastOut && elapsed <= 820) {
          const u = smoothstep(420, 820, elapsed);
          const restW = side === 'L' ? LANDMARKS.wristL : LANDMARKS.wristR;
          out[side] = {
            ...mem.lastOut,
            x: mem.lastOut.x + (restW.x - mem.lastOut.x) * u,
            y: mem.lastOut.y + (restW.y - mem.lastOut.y) * u,
            poseHint: null,
          };
          activeSides.add(side);
          this.stats.handBadges[side] = '';
          this.stats.handSources[side] = 'return';
        } else {
          mem.lastOut = null;
          mem.lastLms = null;
          mem.badge = '';
          mem.source = 'none';
          mem.hasPoseOffset = false;
          mem.poseOffsetX = 0;
          mem.poseOffsetY = 0;
          this.filterBank.reset(`hand:${side}:`);
          this.filterBank.reset(`pose:${side}:`);
          this.stats.handBadges[side] = '';
          this.stats.handSources[side] = '';
        }
      }
    }

    this._latestHands = renderedHands;
    this.stats.handsDetected = rawHandsCount;
    return activeSides.size > 0 ? out : null;
  }

  /**
   * Computes view-angle-invariant 5-finger curl [0..1], spread [-0.45..1.0],
   * and signed palm normal Z (> 0 palm facing camera, < 0 back of hand).
   */
  _solve3DFingers(w, rawHandedness) {
    // Joint index chains: [MCP, PIP, DIP, TIP]
    const chains = {
      index: [5, 6, 7, 8],
      middle: [9, 10, 11, 12],
      ring: [13, 14, 15, 16],
      pinky: [17, 18, 19, 20],
    };
    const wrist = w[0];
    const res = { thumb: 0, index: 0, middle: 0, ring: 0, pinky: 0, spread: 0.15, palmScore: 0.3 };

    // 1. Index..Pinky curls from sum of 3D joint flexion angles (MCP + PIP + DIP)
    for (const [name, [mcp, pip, dip, tip]] of Object.entries(chains)) {
      const v0 = vecSub(w[mcp], wrist);
      const v1 = vecSub(w[pip], w[mcp]);
      const v2 = vecSub(w[dip], w[pip]);
      const v3 = vecSub(w[tip], w[dip]);

      const aMcp = angleBetweenVecs(v0, v1);
      const aPip = angleBetweenVecs(v1, v2);
      const aDip = angleBetweenVecs(v2, v3);
      const totalRad = aMcp * 0.72 + aPip * 1.05 + aDip * 0.85;
      // Straight finger ~0.18 rad; fully curled fist ~3.15 rad
      res[name] = clamp((totalRad - 0.25) / 2.65, 0, 1);
    }

    // 2. Thumb curl: combination of MCP/IP flexion + tip closeness to pinky/ring MCP
    const tv0 = vecSub(w[2], w[1]);
    const tv1 = vecSub(w[3], w[2]);
    const tv2 = vecSub(w[4], w[3]);
    const thumbBend = angleBetweenVecs(tv0, tv1) * 0.85 + angleBetweenVecs(tv1, tv2) * 1.15;
    const palmW = Math.max(1e-4, vecLen(vecSub(w[5], w[17])));
    const tipToPinkyBase = vecLen(vecSub(w[4], w[17])) / palmW;
    const bendNorm = clamp((thumbBend - 0.18) / 1.45, 0, 1);
    const acrossNorm = clamp((1.55 - tipToPinkyBase) / 0.85, 0, 1);
    res.thumb = clamp(Math.max(bendNorm, acrossNorm * 0.92), 0, 1);

    // 3. Finger spread (splay angle between extended index/middle/ring/pinky proximal bones)
    const dIdx = vecSub(w[6], w[5]);
    const dMid = vecSub(w[10], w[9]);
    const dRng = vecSub(w[14], w[13]);
    const dPnk = vecSub(w[18], w[17]);
    const avgSplay =
      (angleBetweenVecs(dIdx, dMid) + angleBetweenVecs(dMid, dRng) + angleBetweenVecs(dRng, dPnk)) / 3;
    res.spread = clamp((avgSplay - 0.14) * 3.1, -0.45, 1.0);

    // 4. Palm normal via 3D cross product of (wrist -> indexMCP) x (wrist -> pinkyMCP)
    const vIdx = vecSub(w[5], wrist);
    const vPnk = vecSub(w[17], wrist);
    const normal = vecCross(vIdx, vPnk);
    const nLen = vecLen(normal);
    if (nLen > 1e-6) {
      const nz = normal.z / nLen;
      // Right-hand vs Left-hand chirality flips cross product sign
      const handSign = rawHandedness === 'Left' ? -1 : 1;
      res.palmScore = nz * handSign;
    }

    return res;
  }

  /**
   * Combines MediaPipe's trained GestureRecognizer with 3 lightweight geometric checks
   * for OK, Three-Fingers, and Cat-Paw signs (zero reinventing of basic gestures!).
   */
  _classifyHandSign(mpGesture, c, w) {
    // 1. Check OK sign (thumb tip #4 pinching index tip #8 while middle/ring/pinky are extended)
    const palmW = Math.max(1e-4, vecLen(vecSub(w[5], w[17])));
    const pinchDist = vecLen(vecSub(w[4], w[8])) / palmW;
    if (pinchDist < 0.42 && c.middle < 0.42 && c.ring < 0.45 && c.pinky < 0.48) {
      return 'ok';
    }

    // 2. Check Three-Fingers sign (index + middle + ring extended, pinky + thumb curled)
    if (c.index < 0.32 && c.middle < 0.32 && c.ring < 0.35 && c.pinky > 0.62 && c.thumb > 0.48) {
      return 'three';
    }

    // 3. Trust MediaPipe's trained neural GestureRecognizer when confident
    if (mpGesture && mpGesture.score >= 0.58) {
      const mapped = MP_GESTURE_TO_SPRITE[mpGesture.categoryName];
      if (mapped) return mapped;
    }

    // 4. Check cute Cat-Paw (all 4 fingers half-curled ~0.38..0.76, neither flat open nor tight fist)
    const avg4 = (c.index + c.middle + c.ring + c.pinky) * 0.25;
    if (avg4 >= 0.38 && avg4 <= 0.74 && c.index > 0.30 && c.middle > 0.30 && c.ring > 0.30) {
      return 'catpaw';
    }

    // 5. Fallback geometric summary for crisp transitions
    if (c.index < 0.3 && c.middle < 0.3 && c.ring > 0.65 && c.pinky > 0.65) return 'peace';
    if (c.index < 0.3 && c.middle > 0.65 && c.ring > 0.65 && c.pinky > 0.65) return 'point';
    if (c.thumb < 0.32 && c.index > 0.65 && c.middle > 0.65 && c.ring > 0.65 && c.pinky > 0.65) return 'thumbsup';
    if (avg4 > 0.75) return 'fist';
    if (avg4 < 0.26) return 'open';
    return 'relaxed';
  }

  _clearWireframeCanvas() {
    if (!this.wireframeCanvas || !this.wireframeCtx) return;
    const ctx = this.wireframeCtx;
    ctx.clearRect(0, 0, this.wireframeCanvas.width, this.wireframeCanvas.height);
  }

  /**
   * Renders the iconic glowing neon FACE WIREFRAME (+ dual 21-point hand skeletons)
   * inside the bottom-left dock, inspired by BV1bMCtzXEyx.
   */
  _renderWireframe() {
    if (!this.renderWireframeEnabled) return;
    const canvas = this.wireframeCanvas;
    const ctx = this.wireframeCtx;
    if (!canvas || !ctx) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const cssW = canvas.clientWidth || 236;
    const cssH = canvas.clientHeight || 148;
    const wantW = Math.round(cssW * dpr);
    const wantH = Math.round(cssH * dpr);
    if (canvas.width !== wantW || canvas.height !== wantH) {
      canvas.width = wantW;
      canvas.height = wantH;
    }

    ctx.save();
    ctx.scale(dpr, dpr);

    // 1. Cyber dark backdrop
    ctx.fillStyle = '#070912';
    ctx.fillRect(0, 0, cssW, cssH);

    // Subtle HUD grid lines
    ctx.strokeStyle = 'rgba(106, 167, 255, 0.09)';
    ctx.lineWidth = 1;
    for (let x = 24; x < cssW; x += 24) {
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, cssH);
      ctx.stroke();
    }
    for (let y = 24; y < cssH; y += 24) {
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(cssW, y);
      ctx.stroke();
    }

    // 2. Optional faint webcam underlay ONLY when user turns off Privacy Wireframe mode
    if (!this.privacyWireframe && this.running && this._video && this._video.readyState >= 2) {
      ctx.save();
      ctx.globalAlpha = 0.24;
      if (this.mirror) {
        ctx.translate(cssW, 0);
        ctx.scale(-1, 1);
      }
      ctx.drawImage(this._video, 0, 0, cssW, cssH);
      ctx.restore();
    }

    const mapPt = (pt) => ({
      x: (this.mirror ? 1 - pt.x : pt.x) * cssW,
      y: pt.y * cssH,
    });

    const drawConnections = (lms, conns, strokeStyle, lineWidth = 1, glow = 0) => {
      if (!conns || !conns.length) return;
      ctx.save();
      ctx.strokeStyle = strokeStyle;
      ctx.lineWidth = lineWidth;
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      if (glow > 0) {
        ctx.shadowColor = strokeStyle;
        ctx.shadowBlur = glow;
      }
      ctx.beginPath();
      for (let i = 0; i < conns.length; i++) {
        const c = conns[i];
        const aIdx = Array.isArray(c) ? c[0] : c.start;
        const bIdx = Array.isArray(c) ? c[1] : c.end;
        const a = lms[aIdx];
        const b = lms[bIdx];
        if (!a || !b) continue;
        const pa = mapPt(a);
        const pb = mapPt(b);
        ctx.moveTo(pa.x, pa.y);
        ctx.lineTo(pb.x, pb.y);
      }
      ctx.stroke();
      ctx.restore();
    };

    const drawLoop = (lms, ids, strokeStyle, lineWidth = 1.2, glow = 0) => {
      ctx.save();
      ctx.strokeStyle = strokeStyle;
      ctx.lineWidth = lineWidth;
      if (glow > 0) {
        ctx.shadowColor = strokeStyle;
        ctx.shadowBlur = glow;
      }
      ctx.beginPath();
      let started = false;
      for (let i = 0; i < ids.length; i++) {
        const p = lms[ids[i]];
        if (!p) continue;
        const m = mapPt(p);
        if (!started) {
          ctx.moveTo(m.x, m.y);
          started = true;
        } else {
          ctx.lineTo(m.x, m.y);
        }
      }
      ctx.stroke();
      ctx.restore();
    };

    // 3. Draw glowing 478-landmark Face Wireframe
    const flms = this._latestFaceLms;
    if (flms) {
      const FL = this._mpModule?.FaceLandmarker;
      if (FL && FL.FACE_LANDMARKS_FACE_OVAL && !this.simulating) {
        // Real MediaPipe 478-point full tesselation + neon feature highlights
        drawConnections(flms, FL.FACE_LANDMARKS_TESSELATION, 'rgba(92, 210, 255, 0.18)', 0.55, 0);
        drawConnections(flms, FL.FACE_LANDMARKS_FACE_OVAL, 'rgba(116, 184, 255, 0.85)', 1.25, 6);
        drawConnections(flms, FL.FACE_LANDMARKS_LEFT_EYEBROW, '#a78bfa', 1.35, 5);
        drawConnections(flms, FL.FACE_LANDMARKS_RIGHT_EYEBROW, '#a78bfa', 1.35, 5);
        drawConnections(flms, FL.FACE_LANDMARKS_LEFT_EYE, '#f472b6', 1.4, 7);
        drawConnections(flms, FL.FACE_LANDMARKS_RIGHT_EYE, '#fbbf24', 1.4, 7);
        drawConnections(flms, FL.FACE_LANDMARKS_LEFT_IRIS, '#ff9ad5', 1.2, 6);
        drawConnections(flms, FL.FACE_LANDMARKS_RIGHT_IRIS, '#fde68a', 1.2, 6);
        drawConnections(flms, FL.FACE_LANDMARKS_LIPS, '#ff779d', 1.35, 6);
      } else {
        // Clean geometric wireframe for demo simulation or synthetic frames
        drawLoop(flms, FALLBACK_FACE_LOOPS.oval, 'rgba(116, 184, 255, 0.88)', 1.3, 6);
        drawLoop(flms, FALLBACK_FACE_LOOPS.nose, 'rgba(116, 224, 255, 0.65)', 1.0, 3);
        drawLoop(flms, FALLBACK_FACE_LOOPS.leftBrow, '#a78bfa', 1.35, 5);
        drawLoop(flms, FALLBACK_FACE_LOOPS.rightBrow, '#a78bfa', 1.35, 5);
        drawLoop(flms, FALLBACK_FACE_LOOPS.leftEye, '#fbbf24', 1.45, 7);
        drawLoop(flms, FALLBACK_FACE_LOOPS.rightEye, '#f472b6', 1.45, 7);
        drawLoop(flms, FALLBACK_FACE_LOOPS.lipsOuter, '#ff779d', 1.35, 6);
        drawLoop(flms, FALLBACK_FACE_LOOPS.lipsInner, 'rgba(255, 160, 190, 0.72)', 0.9, 3);
        // Glowing heterochromia iris dots (screen-left pink, screen-right gold!)
        for (const [idx, color] of [[468, '#fde68a'], [473, '#ff9ad5']]) {
          if (flms[idx]) {
            const p = mapPt(flms[idx]);
            ctx.save();
            ctx.fillStyle = color;
            ctx.shadowColor = color;
            ctx.shadowBlur = 7;
            ctx.beginPath();
            ctx.arc(p.x, p.y, 2.3, 0, Math.PI * 2);
            ctx.fill();
            ctx.restore();
          }
        }
      }
    } else {
      // Waiting for face prompt
      ctx.fillStyle = 'rgba(147, 155, 194, 0.78)';
      ctx.font = '11px "Segoe UI", "PingFang SC", sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('请将面部对准摄像头...', cssW * 0.5, cssH * 0.5 + 4);
    }

    // 3.5 Draw Option 1B glowing upper-body Pose skeleton (shoulders -> elbows -> wrists)
    const plms = this._latestPoseLms;
    if (this.handTrackingEnabled && this.poseAssistEnabled && plms && plms.length >= 17) {
      const drawPoseEdge = (aIdx, bIdx, color) => {
        const a = plms[aIdx];
        const b = plms[bIdx];
        if (!a || !b) return;
        const visA = typeof a.visibility === 'number' ? a.visibility : 1;
        const visB = typeof b.visibility === 'number' ? b.visibility : 1;
        if (visA < 0.35 || visB < 0.35) return;
        const pa = mapPt(a);
        const pb = mapPt(b);
        ctx.save();
        ctx.strokeStyle = color;
        ctx.lineWidth = 1.6;
        ctx.lineCap = 'round';
        ctx.shadowColor = color;
        ctx.shadowBlur = 5;
        ctx.beginPath();
        ctx.moveTo(pa.x, pa.y);
        ctx.lineTo(pb.x, pb.y);
        ctx.stroke();
        ctx.restore();
      };
      drawPoseEdge(11, 12, 'rgba(167, 139, 250, 0.72)');
      const colLeftSubj = this.mirror ? 'rgba(94, 234, 212, 0.72)' : 'rgba(251, 191, 36, 0.72)';
      const colRightSubj = this.mirror ? 'rgba(251, 191, 36, 0.72)' : 'rgba(94, 234, 212, 0.72)';
      drawPoseEdge(11, 13, colLeftSubj);
      drawPoseEdge(13, 15, colLeftSubj);
      drawPoseEdge(12, 14, colRightSubj);
      drawPoseEdge(14, 16, colRightSubj);

      // Glowing shoulder / elbow / wrist dots
      for (const idx of [11, 12, 13, 14, 15, 16]) {
        const pt = plms[idx];
        if (!pt || (typeof pt.visibility === 'number' && pt.visibility < 0.38)) continue;
        const p = mapPt(pt);
        ctx.save();
        ctx.fillStyle = idx <= 12 ? '#c4b5fd' : '#e0f2fe';
        ctx.shadowColor = '#a78bfa';
        ctx.shadowBlur = 5;
        ctx.beginPath();
        ctx.arc(p.x, p.y, idx <= 12 ? 2.4 : 2.0, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();
      }
    }

    // 4. Draw glowing 21-point Hand Skeletons (and subtle coasting ghost during 420ms anti-drop hold)
    const handConns = this._mpModule?.GestureRecognizer?.HAND_CONNECTIONS || FALLBACK_HAND_CONNECTIONS;
    for (const h of this._latestHands) {
      const color = h.side === 'L' ? '#5eead4' : '#fbbf24';
      ctx.save();
      if (h.ghost) ctx.globalAlpha = 0.42;
      drawConnections(h.lms, handConns, color, 1.35, h.ghost ? 2 : 6);
      // Highlight wrist + 5 fingertips
      ctx.fillStyle = '#ffffff';
      ctx.shadowColor = color;
      ctx.shadowBlur = h.ghost ? 2 : 6;
      for (const idx of [0, 4, 8, 12, 16, 20]) {
        const pt = h.lms[idx];
        if (!pt) continue;
        const p = mapPt(pt);
        ctx.beginPath();
        ctx.arc(p.x, p.y, idx === 0 ? 2.6 : 2.0, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.restore();
    }

    // Subtle hand-zone edge frame guide when hand tracking is ON
    if (this.handTrackingEnabled) {
      ctx.save();
      ctx.strokeStyle = 'rgba(251, 191, 36, 0.22)';
      ctx.setLineDash([4, 4]);
      ctx.lineWidth = 1;
      ctx.strokeRect(8, 18, cssW - 16, cssH - 26);
      ctx.restore();
    }

    // Closed-eye calibration live overlay banner
    if (this._closeCalib.active) {
      ctx.save();
      ctx.fillStyle = 'rgba(15, 23, 42, 0.78)';
      ctx.fillRect(10, cssH * 0.5 - 16, cssW - 20, 32);
      ctx.strokeStyle = 'rgba(251, 191, 36, 0.85)';
      ctx.lineWidth = 1.2;
      ctx.strokeRect(10, cssH * 0.5 - 16, cssW - 20, 32);
      ctx.fillStyle = '#fde68a';
      ctx.font = '600 11px "Segoe UI", "PingFang SC", sans-serif';
      ctx.textAlign = 'center';
      const sec = (this.stats.closeCalibRemainMs / 1000).toFixed(1);
      ctx.fillText(`😌 请保持自然闭眼 (${sec}s)...`, cssW * 0.5, cssH * 0.5 + 4);
      ctx.restore();
    }

    // 5. Corner HUD telemetry chips (compact format on narrow mobile PiP dock)
    const isCompactHud = cssW < 170;
    ctx.fillStyle = 'rgba(116, 224, 255, 0.85)';
    ctx.font = isCompactHud
      ? '600 8px "Cascadia Code", Consolas, monospace'
      : '600 9px "Cascadia Code", Consolas, monospace';
    ctx.textAlign = 'left';
    const modeTag = this.simulating ? 'SIM' : this.delegateUsed;
    const faceTag = this.stats.faceDetected ? 'FACE:OK' : 'FACE:--';
    const poseTag = this.handTrackingEnabled && this.poseAssistEnabled
      ? (this.stats.poseDetected ? ' POSE:OK' : ' POSE:--')
      : '';
    const handTag = this.handTrackingEnabled ? ` H:${this.stats.handsDetected}` : '';
    const glTag = this.glassesMode ? ' 👓' : '';
    const wkTag = this.stats.winkSide ? ` 😉${this.stats.winkSide}` : '';
    const hudText = isCompactHud
      ? `${modeTag}·${this.stats.faceDetected ? 'OK' : '--'}${handTag}${wkTag}`
      : `${modeTag}·${faceTag}${poseTag}${handTag}${glTag}${wkTag}`;
    ctx.fillText(hudText, 7, 13, Math.max(40, cssW - 14));

    if (this.stats.handBadges.L || this.stats.handBadges.R) {
      ctx.textAlign = 'right';
      ctx.fillStyle = '#fde68a';
      const txt = [
        this.stats.handBadges.L ? `L:${this.stats.handBadges.L}` : '',
        this.stats.handBadges.R ? `R:${this.stats.handBadges.R}` : '',
      ].filter(Boolean).join(isCompactHud ? ' ' : '  ');
      ctx.fillText(txt, cssW - 7, cssH - 7, Math.max(40, cssW - 14));
    }

    // Subtle cyberpunk corner brackets
    ctx.strokeStyle = 'rgba(167, 139, 250, 0.55)';
    ctx.lineWidth = 1.4;
    const b = 9;
    const corners = [
      [[2, b], [2, 2], [b, 2]],
      [[cssW - b, 2], [cssW - 2, 2], [cssW - 2, b]],
      [[2, cssH - b], [2, cssH - 2], [b, cssH - 2]],
      [[cssW - b, cssH - 2], [cssW - 2, cssH - 2], [cssW - 2, cssH - b]],
    ];
    for (const pts of corners) {
      ctx.beginPath();
      ctx.moveTo(pts[0][0], pts[0][1]);
      ctx.lineTo(pts[1][0], pts[1][1]);
      ctx.lineTo(pts[2][0], pts[2][1]);
      ctx.stroke();
    }

    ctx.restore();
  }
}
