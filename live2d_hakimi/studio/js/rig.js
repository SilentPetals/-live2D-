/**
 * Hakimi Live2D Studio — Hierarchical 2.5D Skeletal & Mesh Deformer (v3)
 *
 * Upgrades:
 * - Seamless Bare-Shoulder Skinning: Dynamic clavicle shrug on 07_torso + continuous deltoid
 *   LBS soft-blend on 09a/10a_upper_arm + soft elbow-rim cloth wrap on 09b/10b_forearm
 * - Dual-Track Hand Engine:
 *     Track 1: 10 hot-swappable cel-shaded hand sprites (relaxed + 9 Nano Banana gestures)
 *     Track 2: Dual-Side (Palm-Front & Back-of-Hand) independent 5-finger articulated rig
 *              with 3-phalanx 2.5D curl foreshortening, spread splay, and depth shading
 * - Analytical 2-Bone IK solver (`solveArmIK`) & live skeleton export (`this.boneLines`)
 */

import { LANDMARKS, CENTER_X, FINGER_KEYS } from './config.js';

const DEG2RAD = Math.PI / 180;
const RAD2DEG = 180 / Math.PI;

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function smoothstep(edge0, edge1, x) {
  const t = clamp((x - edge0) / (edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

function rotatePoint(x, y, px, py, rad) {
  const cos = Math.cos(rad);
  const sin = Math.sin(rad);
  const dx = x - px;
  const dy = y - py;
  return [px + dx * cos - dy * sin, py + dx * sin + dy * cos];
}

function wrapAngleRad(a) {
  while (a > Math.PI) a -= Math.PI * 2;
  while (a < -Math.PI) a += Math.PI * 2;
  return a;
}

function evalCubicBezier(p0x, p0y, p1x, p1y, p2x, p2y, p3x, p3y, t, nSign) {
  const u = 1 - t;
  const uu = u * u;
  const tt = t * t;
  const x = uu * u * p0x + 3 * uu * t * p1x + 3 * u * tt * p2x + tt * t * p3x;
  const y = uu * u * p0y + 3 * uu * t * p1y + 3 * u * tt * p2y + tt * t * p3y;
  const dx = 3 * uu * (p1x - p0x) + 6 * u * t * (p2x - p1x) + 3 * tt * (p3x - p2x);
  const dy = 3 * uu * (p1y - p0y) + 6 * u * t * (p2y - p1y) + 3 * tt * (p3y - p2y);
  const ln = Math.hypot(dx, dy) || 1e-6;
  const tx = dx / ln;
  const ty = dy / ln;
  // Normal points DOWN / INWARD (armpit side) symmetrically for both Left (+1) and Right (-1)
  return [x, y, tx, ty, nSign * ty, -nSign * tx];
}

export class Live2DRig {
  constructor(renderer) {
    this.renderer = renderer;
    this.boneLines = [];
    this.handsMeta = null;
    this.spriteTextures = new Map();
    this.handSlotVisible = { L: true, R: true };

    // Precompute rest-pose arm bone geometry for exact 2-Bone IK
    this.armRest = {
      L: this._computeArmRest(LANDMARKS.shoulderL, LANDMARKS.elbowL, LANDMARKS.wristL, LANDMARKS.handL),
      R: this._computeArmRest(LANDMARKS.shoulderR, LANDMARKS.elbowR, LANDMARKS.wristR, LANDMARKS.handR),
    };

    // Live world-space joint coordinates updated every frame (for IK drag handles & Stage 4)
    this.joints = {
      shoulderL: { ...LANDMARKS.shoulderL },
      elbowL:    { ...LANDMARKS.elbowL },
      wristL:    { ...LANDMARKS.wristL },
      handL:     { ...LANDMARKS.handL },
      shoulderR: { ...LANDMARKS.shoulderR },
      elbowR:    { ...LANDMARKS.elbowR },
      wristR:    { ...LANDMARKS.wristR },
      handR:     { ...LANDMARKS.handR },
      torsoRollRad: 0,
    };
  }

  setHandAssets(handsMeta, spriteTextures) {
    this.handsMeta = handsMeta;
    this.spriteTextures = spriteTextures || new Map();
  }

  _computeArmRest(sh, el, wr, ha) {
    const uDx = el.x - sh.x;
    const uDy = el.y - sh.y;
    const fDx = wr.x - el.x;
    const fDy = wr.y - el.y;
    const hDx = ha.x - wr.x;
    const hDy = ha.y - wr.y;
    const L1 = Math.hypot(uDx, uDy);
    const L2 = Math.hypot(fDx, fDy);
    return {
      sh, el, wr, ha,
      L1, L2,
      restUpperAngle: Math.atan2(uDy, uDx),
      restForearmAngle: Math.atan2(fDy, fDx),
      upperUnitX: uDx / L1,
      upperUnitY: uDy / L1,
      forearmUnitX: fDx / L2,
      forearmUnitY: fDy / L2,
      handOffLen: Math.hypot(hDx, hDy),
    };
  }

  /**
   * Analytical 2-Bone IK Solver (upgraded for Stage 4.2 Option 1B Pose+Hand Fusion):
   * Given a desired target palm position (targetX, targetY) in master 1152x1536 coordinates
   * and an optional `poseHint` ({ elbowX, elbowY, elbowConf, poseUpperRad, poseForearmRad,
   * fkBlend, wristDeg }), returns smooth anatomical { shoulderDeg, elbowDeg, wristDeg }.
   */
  solveArmIK(side, targetX, targetY, poseHint = null) {
    const isLeft = side === 'L';
    const sign = isLeft ? 1 : -1;
    const rest = this.armRest[side];
    const sh = isLeft ? this.joints.shoulderL : this.joints.shoulderR;
    const baseRoll = this.joints.torsoRollRad * 0.45;

    // Shift palm drag target slightly back along shoulder->target to locate wrist target
    const rawDx = targetX - sh.x;
    const rawDy = targetY - sh.y;
    const rawDist = Math.max(1, Math.hypot(rawDx, rawDy));
    const wristDist = Math.max(1, rawDist - rest.handOffLen * 0.68);
    const wx = sh.x + (rawDx / rawDist) * wristDist;
    const wy = sh.y + (rawDy / rawDist) * wristDist;

    const L1 = rest.L1;
    const L2 = rest.L2;
    const dx = wx - sh.x;
    const dy = wy - sh.y;
    const minD = Math.abs(L2 - L1) + 18;
    const maxD = L1 + L2 - 4;
    const d = clamp(Math.hypot(dx, dy), minD, maxD);

    const dirAngle = Math.atan2(dy, dx);

    // Law of cosines for shoulder interior offset alpha
    const cosAlpha = clamp((L1 * L1 + d * d - L2 * L2) / (2 * L1 * d), -1, 1);
    const alpha = Math.acos(cosAlpha);

    // Choose anatomical elbow bend:
    // Normally elbow bows outward & downward (opposite to head/chest center).
    // For viewer's Left arm: outward-downward elbow is CCW (-alpha); Right arm is CW (+alpha).
    // Wait: check if target is near the waist/hip (forking outward for hands-on-hips):
    // When target is below shoulder & close to waist (y > sh.y + 150 && |dx| < 120),
    // flip elbow outward (+alpha on Left, -alpha on Right) so dragging hand to hip naturally poses hands-on-hips!
    // Option 1B Pose-guided elbow pole selection (falls back to near-hip fork heuristic)
    const upperA = dirAngle - sign * alpha; // default natural downward/inward bend
    const upperB = dirAngle + sign * alpha; // flared outward/upward bend
    let upperAngle;
    if (
      poseHint &&
      typeof poseHint.elbowX === 'number' &&
      typeof poseHint.elbowY === 'number' &&
      (poseHint.elbowConf || 0) > 0.35
    ) {
      const exA = sh.x + Math.cos(upperA) * L1;
      const eyA = sh.y + Math.sin(upperA) * L1;
      const exB = sh.x + Math.cos(upperB) * L1;
      const eyB = sh.y + Math.sin(upperB) * L1;
      const distA = Math.hypot(exA - poseHint.elbowX, eyA - poseHint.elbowY);
      const distB = Math.hypot(exB - poseHint.elbowX, eyB - poseHint.elbowY);
      // Slight 22px bias toward default anatomical bend A prevents sudden branch flips on straight arms
      upperAngle = distB + 22 < distA ? upperB : upperA;
    } else {
      const nearHip = dy > 165 && Math.abs(dx) < 115;
      upperAngle = nearHip ? upperB : upperA;
    }

    const ex = sh.x + Math.cos(upperAngle) * L1;
    const ey = sh.y + Math.sin(upperAngle) * L1;
    const forearmAngle = Math.atan2(wy - ey, wx - ex);

    // Convert live world bone angles back into our symmetric degree parameters
    const shDeltaRad = wrapAngleRad(upperAngle - rest.restUpperAngle - baseRoll);
    const elDeltaRad = wrapAngleRad(forearmAngle - rest.restForearmAngle - baseRoll - shDeltaRad);

    let shoulderDeg = clamp(shDeltaRad * sign * RAD2DEG, -25, 125);
    let elbowDeg = clamp(elDeltaRad * sign * RAD2DEG, -92, 148);

    // Optional gentle blend toward real 3-joint Pose FK angles (makes shoulder raises, elbow flares,
    // and sideways waving feel organically connected to the user's actual upper-arm posture!)
    if (
      poseHint &&
      typeof poseHint.poseUpperRad === 'number' &&
      typeof poseHint.poseForearmRad === 'number' &&
      (poseHint.fkBlend || 0) > 0.01
    ) {
      const fkShRad = wrapAngleRad(poseHint.poseUpperRad - rest.restUpperAngle - baseRoll);
      const fkElRad = wrapAngleRad(poseHint.poseForearmRad - rest.restForearmAngle - baseRoll - fkShRad);
      const fkShDeg = clamp(fkShRad * sign * RAD2DEG, -25, 125);
      const fkElDeg = clamp(fkElRad * sign * RAD2DEG, -92, 148);
      const b = clamp(poseHint.fkBlend, 0, 0.55);
      shoulderDeg = shoulderDeg * (1 - b) + fkShDeg * b;
      elbowDeg = elbowDeg * (1 - b) + fkElDeg * b;
    }

    // Natural wrist angle: use live hand/pose wrist tilt when available, else relaxed follow-through
    const wristDeg =
      poseHint && typeof poseHint.wristDeg === 'number'
        ? clamp(poseHint.wristDeg, -36, 36)
        : clamp(-elbowDeg * 0.16, -32, 32);

    return { shoulderDeg, elbowDeg, wristDeg };
  }

  /**
   * Deform all meshes (including dynamic dual-track hands) for the current frame and upload to GPU.
   */
  evaluate(params, phys, settings, handStates = null) {
    const L = LANDMARKS;
    const breath = phys.breath; // 0..1
    const fingerBoneLines = [];

    // Combined body & hip motion
    const hipDx = params.bodyAngleX * 1.45 + phys.waistSwayX;
    const hipDy = phys.waistBobY - breath * 2.2;
    const bodyYaw = clamp(params.bodyAngleX / 15, -1.2, 1.2);
    const totalBodyRollDeg = params.bodyAngleZ + phys.waistSwayRoll;
    const hipRoll = totalBodyRollDeg * 0.28 * DEG2RAD;
    const torsoRoll = totalBodyRollDeg * 0.72 * DEG2RAD;
    this.joints.torsoRollRad = torsoRoll;

    // Anatomical clavicle shrug driven smoothly by shoulder elevation (0..+125 deg)
    const shrugL = smoothstep(8, 112, params.armLShoulder || 0);
    const shrugR = smoothstep(8, 112, params.armRShoulder || 0);

    const evalPelvis = (x, y) => {
      const [rx, ry] = rotatePoint(x, y, L.pelvis.x, L.pelvis.y, hipRoll);
      return [rx + hipDx, ry + hipDy];
    };

    const evalTorso = (x, y) => {
      const chestFactor = smoothstep(640, 380, y);
      let tx = x;
      let ty = y;
      const bScaleX = 1 + breath * 0.014 * chestFactor;
      const bScaleY = 1 + breath * 0.011 * chestFactor;
      tx = L.chest.x + (tx - L.chest.x) * bScaleX;
      ty = L.chest.y + (ty - L.chest.y) * bScaleY - breath * 5.2 * chestFactor;

      // Subtle trapezius/halter lift when raising arms (keeps tucked clavicle & halter strap 100% locked!)
      if (y < 445) {
        const yShrug = smoothstep(442, 354, y);
        if (x < 558 && shrugL > 0.001) {
          const wL = smoothstep(558, 496, x) * yShrug;
          ty -= shrugL * 3.5 * wL;
          tx += shrugL * 1.5 * wL;
        } else if (x > 594 && shrugR > 0.001) {
          const wR = smoothstep(594, 656, x) * yShrug;
          ty -= shrugR * 3.5 * wR;
          tx -= shrugR * 1.5 * wR;
        }
      }

      const dxCenter = tx - CENTER_X;
      tx += bodyYaw * 7.5 * chestFactor;
      tx = CENTER_X + (tx - CENTER_X) * (1 - Math.abs(bodyYaw) * 0.032 * chestFactor);
      ty += bodyYaw * dxCenter * 0.012 * chestFactor;

      const waistWeight = smoothstep(640, 520, y);
      const [wx, wy] = rotatePoint(tx, ty, L.waist.x, L.waist.y, torsoRoll * waistWeight);
      return evalPelvis(wx, wy);
    };

    // Live torso/pelvis joints
    const [livePelvisX, livePelvisY] = evalPelvis(L.pelvis.x, L.pelvis.y);
    const [liveWaistX, liveWaistY] = evalTorso(L.waist.x, L.waist.y);
    const [liveNeckX, liveNeckY] = evalTorso(L.neck.x, L.neck.y);
    const [liveShLX, liveShLY] = evalTorso(L.shoulderL.x, L.shoulderL.y);
    const [liveShRX, liveShRY] = evalTorso(L.shoulderR.x, L.shoulderR.y);
    const [liveHipLX, liveHipLY] = evalPelvis(L.hipL.x, L.hipL.y);
    const [liveHipRX, liveHipRY] = evalPelvis(L.hipR.x, L.hipR.y);

    this.joints.shoulderL.x = liveShLX;
    this.joints.shoulderL.y = liveShLY;
    this.joints.shoulderR.x = liveShRX;
    this.joints.shoulderR.y = liveShRY;

    // Head 2.5D rotation state
    const yaw = clamp(params.angleX / 30, -1.25, 1.25);
    const pitch = clamp(params.angleY / 30, -1.25, 1.25);
    const headRoll = (params.angleZ * DEG2RAD) + totalBodyRollDeg * 0.52 * DEG2RAD;
    const headCos = Math.cos(headRoll);
    const headSin = Math.sin(headRoll);

    const headToWorld = (hx, hy) => {
      const dx = hx - L.neck.x;
      const dy = hy - L.neck.y;
      return [
        liveNeckX + dx * headCos - dy * headSin,
        liveNeckY + dx * headSin + dy * headCos,
      ];
    };

    const applyHead25D = (x, y, zDepth, perspStrength = 0.085) => {
      const dx = x - L.faceCenter.x;
      let nx = x + yaw * 19.0 * zDepth;
      let ny = y - pitch * 12.5 * zDepth;
      const yawScale = 1 - Math.abs(yaw) * perspStrength;
      const sideBias = 1 + (dx / 120) * yaw * 0.075 * zDepth;
      nx = L.faceCenter.x + (nx - L.faceCenter.x) * yawScale * sideBias;
      const pitchScale = 1 - Math.abs(pitch) * 0.045;
      ny = L.faceCenter.y + (ny - L.faceCenter.y) * pitchScale + (dx * dx) / 26000 * pitch * -14;
      return [nx, ny];
    };

    // ------------------------------------------------------------------
    // 1. LEGS (05_leg_L, 06_leg_R) — Planted shoes + hip IK shear
    // ------------------------------------------------------------------
    const deformLeg = (layerId, hipRest, hipLiveX, hipLiveY, sideSign) => {
      const layer = this.renderer.getLayer(layerId);
      if (!layer) return;
      const dHipX = hipLiveX - hipRest.x;
      const dHipY = hipLiveY - hipRest.y;
      const src = layer.restPos;
      const dst = layer.deformedPos;
      for (let i = 0; i < layer.numVerts; i++) {
        const x = src[i * 2];
        const y = src[i * 2 + 1];
        const u = smoothstep(1445, 795, y);
        const kneeBow = Math.sin(u * Math.PI);
        dst[i * 2] = x + dHipX * u + sideSign * Math.max(0, dHipY) * 0.22 * kneeBow;
        dst[i * 2 + 1] = y + dHipY * Math.pow(u, 1.15);
      }
      layer.uploadDeformedPositions();
    };
    deformLeg('05_leg_L', L.hipL, liveHipLX, liveHipLY, -1);
    deformLeg('06_leg_R', L.hipR, liveHipRX, liveHipRY, 1);

    // ------------------------------------------------------------------
    // 2. TORSO (07_torso)
    // ------------------------------------------------------------------
    {
      const layer = this.renderer.getLayer('07_torso');
      if (layer) {
        const src = layer.restPos;
        const dst = layer.deformedPos;
        for (let i = 0; i < layer.numVerts; i++) {
          const [nx, ny] = evalTorso(src[i * 2], src[i * 2 + 1]);
          dst[i * 2] = nx;
          dst[i * 2 + 1] = ny;
        }
        layer.uploadDeformedPositions();
      }
    }

    // ------------------------------------------------------------------
    // 3. SKIRT (08_skirt)
    // ------------------------------------------------------------------
    {
      const layer = this.renderer.getLayer('08_skirt');
      if (layer) {
        const src = layer.restPos;
        const dst = layer.deformedPos;
        for (let i = 0; i < layer.numVerts; i++) {
          const x = src[i * 2];
          const y = src[i * 2 + 1];
          const t = clamp((y - 585) / 255, 0, 1);
          const side = (x - CENTER_X) / 185;
          const swayX = phys.skirt * 1.15 * Math.pow(t, 1.45);
          const flareX = side * (Math.abs(phys.skirt) * 0.25 + breath * 2.2) * t;
          const waveY = Math.sin(phys.time * 2.2 + side * 2.4) * 1.6 * t * settings.outfitPhysics;
          const [px, py] = evalPelvis(x + swayX + flareX, y + waveY);
          dst[i * 2] = px;
          dst[i * 2 + 1] = py;
        }
        layer.uploadDeformedPositions();
      }
    }

    // ------------------------------------------------------------------
    // 4. ARTICULATED 3-SEGMENT ARMS (Upper Arm -> Forearm/Gravity Bell Sleeve -> Hand)
    // ------------------------------------------------------------------
    const deformArticulatedArm = (side, shLiveX, shLiveY, shDeg, elDeg, wrDeg, sleeveSpring) => {
      const isLeft = side === 'L';
      const sign = isLeft ? 1 : -1;
      const pref = isLeft ? '09' : '10';
      const rest = this.armRest[side];

      // Convert symmetric degree params into world screen-space rotations
      const baseTorsoRoll = torsoRoll * 0.45;
      const shRad = baseTorsoRoll + sign * shDeg * DEG2RAD + sleeveSpring * 0.0008;
      const elRad = shRad + sign * elDeg * DEG2RAD + sleeveSpring * 0.0020;
      const wrRad = elRad + sign * wrDeg * DEG2RAD + sleeveSpring * 0.0028;

      // Forward kinematics: Shoulder -> Elbow -> Wrist -> Palm
      const [elRelX, elRelY] = rotatePoint(rest.el.x, rest.el.y, rest.sh.x, rest.sh.y, shRad);
      const liveElX = elRelX + (shLiveX - rest.sh.x);
      const liveElY = elRelY + (shLiveY - rest.sh.y);

      const [wrRelX, wrRelY] = rotatePoint(rest.wr.x, rest.wr.y, rest.el.x, rest.el.y, elRad);
      const liveWrX = wrRelX + (liveElX - rest.el.x);
      const liveWrY = wrRelY + (liveElY - rest.el.y);

      const [haRelX, haRelY] = rotatePoint(rest.ha.x, rest.ha.y, rest.wr.x, rest.wr.y, wrRad);
      const liveHaX = haRelX + (liveWrX - rest.wr.x);
      const liveHaY = haRelY + (liveWrY - rest.wr.y);

      if (isLeft) {
        this.joints.elbowL.x = liveElX; this.joints.elbowL.y = liveElY;
        this.joints.wristL.x = liveWrX; this.joints.wristL.y = liveWrY;
        this.joints.handL.x  = liveHaX; this.joints.handL.y  = liveHaY;
      } else {
        this.joints.elbowR.x = liveElX; this.joints.elbowR.y = liveElY;
        this.joints.wristR.x = liveWrX; this.joints.wristR.y = liveWrY;
        this.joints.handR.x  = liveHaX; this.joints.handR.y  = liveHaY;
      }

      // 4A. Upper Arm + Continuous Collarbone Skin (09a / 10a) — Cubic Bezier Centerline Tube Skinning!
      // Deep clavicle behind halter strap (mode 0) stays 100% locked to evalTorso;
      // bare shoulder bend (mode 1) flows along an adaptive C1 Cubic Bezier centerline (zero top V-pinch, zero armpit bulge!);
      // lavender cuff & puffed white sleeve (mode 2) rotate 100% rigidly around live shoulder!
      const ua = this.renderer.getLayer(`${pref}a_upper_arm_${side}`);
      if (ua) {
        const src = ua.restPos;
        const dst = ua.deformedPos;
        const shShiftX = shLiveX - rest.sh.x;
        const shShiftY = shLiveY - rest.sh.y;
        const cosFull = Math.cos(shRad);
        const sinFull = Math.sin(shRad);
        const nSign = isLeft ? 1 : -1;

        // Precompute rest Bezier tube coordinates (mode, tBest, along, perp) once per layer
        let cache = ua._shoulderBezierCache;
        if (!cache || cache.numVerts !== ua.numVerts) {
          const p0x = isLeft ? 526.0 : 1152.0 - 526.0;
          const p0y = 372.5;
          const t0x = isLeft ? -1.0 : 1.0;
          const t0y = 0.0;
          const p3x = isLeft ? 475.5 : 1152.0 - 475.5;
          const p3y = 420.0;
          const t3x = rest.upperUnitX;
          const t3y = rest.upperUnitY;
          const k0 = 42.0;
          const k3 = 38.0;
          const p1x = p0x + k0 * t0x;
          const p1y = p0y + k0 * t0y;
          const p2x = p3x - k3 * t3x;
          const p2y = p3y - k3 * t3y;
          const chordRest = Math.hypot(p3x - p0x, p3y - p0y);

          // Sample rest Bezier finely (201 pts) for exact closest-point projection
          const SAMPLES = 200;
          const c0x = new Float32Array(SAMPLES + 1);
          const c0y = new Float32Array(SAMPLES + 1);
          for (let s = 0; s <= SAMPLES; s++) {
            const pt = evalCubicBezier(p0x, p0y, p1x, p1y, p2x, p2y, p3x, p3y, s / SAMPLES, nSign);
            c0x[s] = pt[0];
            c0y[s] = pt[1];
          }

          const mode = new Uint8Array(ua.numVerts);
          const tArr = new Float32Array(ua.numVerts);
          const alongArr = new Float32Array(ua.numVerts);
          const perpArr = new Float32Array(ua.numVerts);
          const bellArr = new Float32Array(ua.numVerts);

          for (let i = 0; i < ua.numVerts; i++) {
            const x = src[i * 2];
            const y = src[i * 2 + 1];
            const projStart = (x - p0x) * t0x + (y - p0y) * t0y;
            const projEnd = (x - p3x) * t3x + (y - p3y) * t3y;
            if (projEnd >= 0) {
              mode[i] = 2; // Rigid upper arm + cuff + puffed white sleeve
            } else if (projStart <= 0) {
              mode[i] = 0; // Pinned behind dark-navy halter strap
            } else {
              mode[i] = 1; // Smooth Bezier tube shoulder bend
              let bestS = 0;
              let bestD = Infinity;
              for (let s = 0; s <= SAMPLES; s++) {
                const dx = x - c0x[s];
                const dy = y - c0y[s];
                const d2 = dx * dx + dy * dy;
                if (d2 < bestD) {
                  bestD = d2;
                  bestS = s;
                }
              }
              const tBest = bestS / SAMPLES;
              const b = evalCubicBezier(p0x, p0y, p1x, p1y, p2x, p2y, p3x, p3y, tBest, nSign);
              const dx0 = x - b[0];
              const dy0 = y - b[1];
              tArr[i] = tBest;
              alongArr[i] = dx0 * b[2] + dy0 * b[3];
              perpArr[i] = dx0 * b[4] + dy0 * b[5];
              bellArr[i] = Math.pow(Math.sin(Math.PI * tBest), 1.4);
            }
          }
          cache = { numVerts: ua.numVerts, p0x, p0y, t0x, t0y, p3x, p3y, t3x, t3y, k0, k3, chordRest, mode, tArr, alongArr, perpArr, bellArr };
          ua._shoulderBezierCache = cache;
        }

        // Build live Cubic Bezier joining live torso halter anchor -> live rigid upper arm
        const [p0Lx, p0Ly] = evalTorso(cache.p0x, cache.p0y);
        const [p0TipX, p0TipY] = evalTorso(cache.p0x + cache.t0x * 12, cache.p0y + cache.t0y * 12);
        const t0Len = Math.hypot(p0TipX - p0Lx, p0TipY - p0Ly) || 1;
        const t0Lx = (p0TipX - p0Lx) / t0Len;
        const t0Ly = (p0TipY - p0Ly) / t0Len;

        const p3dx = cache.p3x - rest.sh.x;
        const p3dy = cache.p3y - rest.sh.y;
        const p3Lx = rest.sh.x + p3dx * cosFull - p3dy * sinFull + shShiftX;
        const p3Ly = rest.sh.y + p3dx * sinFull + p3dy * cosFull + shShiftY;
        const t3Lx = cache.t3x * cosFull - cache.t3y * sinFull;
        const t3Ly = cache.t3x * sinFull + cache.t3y * cosFull;

        const chordLive = Math.hypot(p3Lx - p0Lx, p3Ly - p0Ly);
        const kLive0 = Math.min(cache.k0 * (chordLive / cache.chordRest), chordLive * 0.40);
        const kLive3 = Math.min(cache.k3 * (chordLive / cache.chordRest), chordLive * 0.38);
        const p1Lx = p0Lx + kLive0 * t0Lx;
        const p1Ly = p0Ly + kLive0 * t0Ly;
        const p2Lx = p3Lx - kLive3 * t3Lx;
        const p2Ly = p3Ly - kLive3 * t3Ly;

        const liveRaiseDeg = (wrapAngleRad(shRad - baseTorsoRoll) * sign) / DEG2RAD;
        const raiseF = clamp(liveRaiseDeg / 80.0, 0.0, 1.15);

        const { mode, tArr, alongArr, perpArr, bellArr } = cache;
        for (let i = 0; i < ua.numVerts; i++) {
          const m = mode[i];
          if (m === 2) {
            const dx = src[i * 2] - rest.sh.x;
            const dy = src[i * 2 + 1] - rest.sh.y;
            dst[i * 2] = rest.sh.x + dx * cosFull - dy * sinFull + shShiftX;
            dst[i * 2 + 1] = rest.sh.y + dx * sinFull + dy * cosFull + shShiftY;
          } else if (m === 0) {
            const [tx, ty] = evalTorso(src[i * 2], src[i * 2 + 1]);
            dst[i * 2] = tx;
            dst[i * 2 + 1] = ty;
          } else {
            const b = evalCubicBezier(p0Lx, p0Ly, p1Lx, p1Ly, p2Lx, p2Ly, p3Lx, p3Ly, tArr[i], nSign);
            const along = alongArr[i];
            const perp = perpArr[i];
            const bell = bellArr[i];
            const perpLive = perp > 0
              ? perp * (1 - 0.14 * raiseF * bell)
              : perp * (1 - 0.05 * raiseF * bell);
            dst[i * 2] = b[0] + along * b[2] + perpLive * b[4];
            dst[i * 2 + 1] = b[1] + along * b[3] + perpLive * b[5];
          }
        }
        ua.uploadDeformedPositions();
      }

      // 4B. Forearm + Wide Flared Bell Sleeve (09b / 10b) — Soft Elbow-Rim Wrap + GRAVITY-DRAPED SLEEVE PHYSICS!
      const fa = this.renderer.getLayer(`${pref}b_forearm_${side}`);
      if (fa) {
        const src = fa.restPos;
        const dst = fa.deformedPos;
        const elShiftX = liveElX - rest.el.x;
        const elShiftY = liveElY - rest.el.y;
        const deltaEl = wrapAngleRad(elRad - shRad);

        const worldArmAngle = rest.restForearmAngle + elRad;
        const armUpFactor = clamp((Math.PI * 0.5 - Math.abs(wrapAngleRad(worldArmAngle - Math.PI * 0.5))) < 0.01
          ? 1.0 : 1.0 - Math.sin(worldArmAngle), 0, 2.0);
        const gravScale = clamp(armUpFactor, 0, 1.6) * settings.outfitPhysics;

        for (let i = 0; i < fa.numVerts; i++) {
          const x = src[i * 2];
          const y = src[i * 2 + 1];
          const dx = x - rest.el.x;
          const dy = y - rest.el.y;

          const proj = dx * rest.forearmUnitX + dy * rest.forearmUnitY;
          const tAlong = clamp(proj / rest.L2, 0, 1.15);
          const perp = Math.abs(-dx * rest.forearmUnitY + dy * rest.forearmUnitX);
          const looseness = smoothstep(14, 70, perp) * smoothstep(0.12, 0.92, tAlong);

          // Soft elbow-rim bend: rounded top cap of navy bell sleeve follows upper-arm slightly so deep bends stay organic
          const elBlend = proj < 28 ? (0.64 + 0.36 * smoothstep(-22, 28, proj)) : 1.0;
          const localElRad = shRad + deltaEl * elBlend;
          const cos2 = Math.cos(localElRad);
          const sin2 = Math.sin(localElRad);

          let wx = rest.el.x + dx * cos2 - dy * sin2 + elShiftX;
          let wy = rest.el.y + dx * sin2 + dy * cos2 + elShiftY;

          if (looseness > 0.002) {
            const gravDropY = gravScale * 34.0 * looseness;
            const springSwayX =
              (sleeveSpring * 0.72 + Math.sin(phys.time * 2.4 - tAlong * 2.6 + sign) * 3.4 * settings.outfitPhysics) *
              looseness;
            wx += springSwayX;
            wy += gravDropY;
          }

          dst[i * 2] = wx;
          dst[i * 2 + 1] = wy;
        }
        fa.uploadDeformedPositions();
      }

      // 4C. Dual-Track Hand (Track 1: 10 Swappable Hand Sprites | Track 2: Dual-Side 5-Finger Articulated Rig)
      const hState = handStates ? handStates[side] : null;
      const slotVis = this.handSlotVisible[side] !== false;
      const fingerLag = sleeveSpring * 0.0045 + Math.sin(phys.time * 2.8 + sign) * 0.024;
      const worldHandAngle = rest.restForearmAngle + wrRad;
      const handRot = worldHandAngle + Math.PI * 0.5; // local -Y (fingers up) -> worldHandAngle!
      const flipX = isLeft ? -1 : 1;

      // Reset visibility across all hand sub-layers for this side
      const origHand = this.renderer.getLayer(`${pref}c_hand_${side}`);
      const sprLayer = this.renderer.getLayer(`${pref}c_sprite_${side}`);
      if (origHand) origHand.visible = false;
      if (sprLayer) sprLayer.visible = false;
      for (const faceKey of ['palm', 'back']) {
        const bL = this.renderer.getLayer(`${pref}c_rig5_${faceKey}_base_${side}`);
        if (bL) bL.visible = false;
        for (const fk of FINGER_KEYS) {
          const fL = this.renderer.getLayer(`${pref}c_rig5_${faceKey}_${fk}_${side}`);
          if (fL) fL.visible = false;
        }
      }

      const mode = hState ? hState.mode : 'sprite';
      const sprSign = hState ? hState.spriteSign : 'relaxed';

      if (slotVis && mode === 'rig5' && this.handsMeta?.rig5) {
        // --- TRACK 2: DUAL-SIDE INDEPENDENT 5-FINGER RIG ---
        const faceKey = hState.facing === 'back' ? 'back' : 'palm';
        const rigInfo = this.handsMeta.rig5[faceKey];
        const sc = rigInfo.masterScale;
        const wr = rigInfo.wrist;
        const spread = clamp(hState.spread ?? 0, -0.7, 1.0);
        const fanSign = faceKey === 'palm' ? 1 : -1;
        const fanMult = { thumb: -0.26, index: -0.14, middle: 0.0, ring: 0.13, pinky: 0.24 };

        const toWorld = (lx, ly, extraLag = 0) => {
          const ox = (lx - wr.x) * sc * flipX;
          const oy = (ly - wr.y) * sc;
          const ang = handRot + extraLag;
          const c = Math.cos(ang);
          const s = Math.sin(ang);
          return [liveWrX + ox * c - oy * s, liveWrY + ox * s + oy * c];
        };

        // Update palm center joint for drag handle
        const [palmWX, palmWY] = toWorld(wr.x, wr.y - 120);
        if (isLeft) { this.joints.handL.x = palmWX; this.joints.handL.y = palmWY; }
        else { this.joints.handR.x = palmWX; this.joints.handR.y = palmWY; }

        // 2a. Base (palm or dorsum)
        const baseLayer = this.renderer.getLayer(`${pref}c_rig5_${faceKey}_base_${side}`);
        if (baseLayer) {
          baseLayer.visible = true;
          const src = baseLayer.restPos;
          const dst = baseLayer.deformedPos;
          const c0 = Math.cos(handRot);
          const s0 = Math.sin(handRot);
          for (let i = 0; i < baseLayer.numVerts; i++) {
            const ox = (src[i * 2] - wr.x) * sc * flipX;
            const oy = (src[i * 2 + 1] - wr.y) * sc;
            dst[i * 2] = liveWrX + ox * c0 - oy * s0;
            dst[i * 2 + 1] = liveWrY + ox * s0 + oy * c0;
          }
          baseLayer.uploadDeformedPositions();
        }

        // 2b. 5 Independent Articulated Fingers (3-phalanx 2.5D curl + spread + shading!)
        for (const fk of FINGER_KEYS) {
          const fLayer = this.renderer.getLayer(`${pref}c_rig5_${faceKey}_${fk}_${side}`);
          const fMeta = rigInfo.fingers[fk];
          if (!fLayer || !fMeta) continue;
          fLayer.visible = true;

          const curl = clamp(hState.curls?.[fk] ?? 0, 0, 1);
          const fp = fMeta.pivot;
          const ux = fMeta.dir.x;
          const uy = fMeta.dir.y;
          const fLen = fMeta.length;
          const spreadRad = fanSign * fanMult[fk] * spread * 0.72;

          // Subtle depth shadow when curling fingers forward over palm or behind dorsum
          if (faceKey === 'palm') {
            fLayer.tint = [1 - 0.03 * curl, 1 - 0.095 * curl, 1 - 0.085 * curl];
          } else {
            fLayer.tint = [1 - 0.06 * curl, 1 - 0.085 * curl, 1 - 0.075 * curl];
          }

          const deformFingerPt = (lx, ly) => {
            const vx = lx - fp.x;
            const vy = ly - fp.y;
            const s = vx * ux + vy * uy;
            const p = -vx * uy + vy * ux;
            if (s <= 0) {
              // Knuckle overlap cap stays pinned seamlessly to palm/back!
              return [lx, ly, 0];
            }
            const t = clamp(s / fLen, 0, 1.08);
            let s2 = s;
            let p2 = p;
            let rotLocal = spreadRad;

            if (fk === 'thumb') {
              // Thumb swings across palm (clockwise on palm-front, CCW on back-front) + distal bend
              const inwardDir = faceKey === 'palm' ? 1 : -1;
              rotLocal = spreadRad + inwardDir * curl * 0.88;
              const th1 = curl * 0.62;
              const th2 = curl * 1.48;
              s2 = t <= 0.45
                ? fLen * t * Math.cos(th1)
                : fLen * (0.45 * Math.cos(th1) + (t - 0.45) * Math.cos(th2));
              p2 = p * (1.0 + 0.06 * Math.sin(th1) * t);
            } else {
              // 3-phalanx anatomical curl: proximal lifts forward, middle+distal tuck down into palm!
              const th1 = curl * 1.32;
              const th2 = curl * 2.52;
              s2 = t <= 0.44
                ? fLen * t * Math.cos(th1)
                : fLen * (0.44 * Math.cos(th1) + (t - 0.44) * Math.cos(th2));
              p2 = p * (1.0 + 0.08 * Math.sin(th1) * smoothstep(0.06, 0.52, t));
              // Slight inward convergence toward middle palm when making a fist
              rotLocal = spreadRad - fanSign * fanMult[fk] * curl * 0.38;
            }

            // Reconstruct point in local hand coordinates and rotate by rotLocal around pivot
            const rux = ux * Math.cos(rotLocal) - uy * Math.sin(rotLocal);
            const ruy = ux * Math.sin(rotLocal) + uy * Math.cos(rotLocal);
            const rpx = -ruy;
            const rpy = rux;
            const nx = fp.x + s2 * rux + p2 * rpx;
            const ny = fp.y + s2 * ruy + p2 * rpy;
            return [nx, ny, t * (1 - curl * 0.6)];
          };

          const src = fLayer.restPos;
          const dst = fLayer.deformedPos;
          for (let i = 0; i < fLayer.numVerts; i++) {
            const [nx, ny, tipW] = deformFingerPt(src[i * 2], src[i * 2 + 1]);
            const [wx, wy] = toWorld(nx, ny, fingerLag * 0.8 * tipW);
            dst[i * 2] = wx;
            dst[i * 2 + 1] = wy;
          }
          fLayer.uploadDeformedPositions();

          // Export live finger skeleton bone for Mesh View!
          const [bpX, bpY] = toWorld(fp.x, fp.y);
          const [ntX, ntY, tw] = deformFingerPt(fMeta.tip.x, fMeta.tip.y);
          const [btX, btY] = toWorld(ntX, ntY, fingerLag * 0.8 * tw);
          fingerBoneLines.push(liveWrX, liveWrY, bpX, bpY, bpX, bpY, btX, btY);
        }
      } else if (slotVis && mode === 'sprite' && sprSign !== 'relaxed' && sprLayer && this.handsMeta?.sprites?.[sprSign]) {
        // --- TRACK 1: HOT-SWAPPABLE CEL-SHADED HAND SPRITE ---
        const info = this.handsMeta.sprites[sprSign];
        const tex = this.spriteTextures.get(sprSign);
        if (tex) sprLayer.setTexture(tex);
        sprLayer.visible = true;

        const sc = info.masterScale;
        const px = info.pivot.x;
        const py = info.pivot.y;
        const src = sprLayer.restPos;
        const dst = sprLayer.deformedPos;
        for (let i = 0; i < sprLayer.numVerts; i++) {
          const ox = (src[i * 2] - px) * sc * flipX;
          const oy = (src[i * 2 + 1] - py) * sc;
          const distW = Math.hypot(ox, oy);
          const tipT = oy < -10 ? smoothstep(26, 92, distW) : 0;
          const ang = handRot + fingerLag * tipT;
          const c = Math.cos(ang);
          const s = Math.sin(ang);
          dst[i * 2] = liveWrX + ox * c - oy * s;
          dst[i * 2 + 1] = liveWrY + ox * s + oy * c;
        }
        sprLayer.uploadDeformedPositions();

        // Update palm center joint for drag handle
        const cH = Math.cos(handRot);
        const sH = Math.sin(handRot);
        const pOff = -44;
        if (isLeft) {
          this.joints.handL.x = liveWrX - pOff * sH;
          this.joints.handL.y = liveWrY + pOff * cH;
        } else {
          this.joints.handR.x = liveWrX - pOff * sH;
          this.joints.handR.y = liveWrY + pOff * cH;
        }
      } else if (slotVis && origHand) {
        // --- ORIGINAL RELAXED A-POSE HAND ---
        origHand.visible = true;
        const src = origHand.restPos;
        const dst = origHand.deformedPos;
        const cos3 = Math.cos(wrRad);
        const sin3 = Math.sin(wrRad);
        const wrShiftX = liveWrX - rest.wr.x;
        const wrShiftY = liveWrY - rest.wr.y;
        for (let i = 0; i < origHand.numVerts; i++) {
          const x = src[i * 2];
          const y = src[i * 2 + 1];
          const dx = x - rest.wr.x;
          const dy = y - rest.wr.y;
          const distW = Math.hypot(dx, dy);
          const tipT = smoothstep(32, 92, distW);
          const localAngle = wrRad + fingerLag * tipT;
          const c = tipT > 0.01 ? Math.cos(localAngle) : cos3;
          const s = tipT > 0.01 ? Math.sin(localAngle) : sin3;
          dst[i * 2] = rest.wr.x + dx * c - dy * s + wrShiftX;
          dst[i * 2 + 1] = rest.wr.y + dx * s + dy * c + wrShiftY;
        }
        origHand.uploadDeformedPositions();
      }
    };

    deformArticulatedArm(
      'L',
      liveShLX,
      liveShLY,
      params.armLShoulder || 0,
      params.armLElbow || 0,
      params.armLWrist || 0,
      phys.sleeveL
    );
    deformArticulatedArm(
      'R',
      liveShRX,
      liveShRY,
      params.armRShoulder || 0,
      params.armRElbow || 0,
      params.armRWrist || 0,
      phys.sleeveR
    );

    // ------------------------------------------------------------------
    // 5. CAT TAIL (01_tail)
    // ------------------------------------------------------------------
    {
      const layer = this.renderer.getLayer('01_tail');
      if (layer) {
        const src = layer.restPos;
        const dst = layer.deformedPos;
        const [rootLiveX, rootLiveY] = evalPelvis(L.tailRoot.x, L.tailRoot.y);
        for (let i = 0; i < layer.numVerts; i++) {
          const x = src[i * 2];
          const y = src[i * 2 + 1];
          const t = clamp((y - L.tailRoot.y) / 500, 0, 1);
          const wagX =
            phys.tail1 * 0.85 * Math.pow(t, 1.32) +
            phys.tail2 * 0.65 * Math.pow(t, 2.25) +
            Math.sin(phys.tailWavePhase - t * 2.6) * 11 * Math.pow(t, 1.5) * settings.tailWag;
          const arcLift = -Math.min(28, (wagX * wagX) * 0.0022) * t;
          const rotRad = (phys.tail1 * 0.0025 + hipRoll * 0.4) * Math.pow(t, 0.8);
          const [rx, ry] = rotatePoint(
            x + wagX,
            y + arcLift,
            L.tailRoot.x,
            L.tailRoot.y,
            rotRad
          );
          dst[i * 2] = rx + (rootLiveX - L.tailRoot.x);
          dst[i * 2 + 1] = ry + (rootLiveY - L.tailRoot.y);
        }
        layer.uploadDeformedPositions();
      }
    }

    // ------------------------------------------------------------------
    // 6. SWALLOWTAIL COAT-TAILS (03_coat_tail_L, 04_coat_tail_R)
    // ------------------------------------------------------------------
    const deformCoatTail = (layerId, root, c1, c2, sideSign) => {
      const layer = this.renderer.getLayer(layerId);
      if (!layer) return;
      const src = layer.restPos;
      const dst = layer.deformedPos;
      const [rootLiveX, rootLiveY] = evalPelvis(root.x, root.y);
      for (let i = 0; i < layer.numVerts; i++) {
        const x = src[i * 2];
        const y = src[i * 2 + 1];
        const t = clamp((y - root.y) / 625, 0, 1);
        const swingX =
          c1 * 0.78 * Math.pow(t, 1.28) +
          c2 * 0.62 * Math.pow(t, 2.2) +
          Math.sin(phys.time * 1.9 - t * 3.1 + sideSign * 0.9) *
            6.5 *
            Math.pow(t, 1.35) *
            settings.outfitPhysics;
        const arcLift = -Math.min(22, (swingX * swingX) * 0.0018) * t;
        const [rx, ry] = rotatePoint(
          x + swingX,
          y + arcLift,
          root.x,
          root.y,
          hipRoll * 0.55
        );
        dst[i * 2] = rx + (rootLiveX - root.x);
        dst[i * 2 + 1] = ry + (rootLiveY - root.y);
      }
      layer.uploadDeformedPositions();
    };
    deformCoatTail('03_coat_tail_L', L.coatLRoot, phys.coatL1, phys.coatL2, -1);
    deformCoatTail('04_coat_tail_R', L.coatRRoot, phys.coatR1, phys.coatR2, 1);

    // ------------------------------------------------------------------
    // 7. BACK HAIR (02_hair_back)
    // ------------------------------------------------------------------
    {
      const layer = this.renderer.getLayer('02_hair_back');
      if (layer) {
        const src = layer.restPos;
        const dst = layer.deformedPos;
        for (let i = 0; i < layer.numVerts; i++) {
          const x = src[i * 2];
          const y = src[i * 2 + 1];
          const t = clamp((y - 200) / 730, 0, 1);
          const side = clamp((x - CENTER_X) / 315, -1, 1);
          const headFollow = 1 - smoothstep(230, 760, y) * 0.65;
          let [hx, hy] = applyHead25D(x, y, -0.82 * headFollow, 0.05);

          const [wx, wy] = headToWorld(hx, hy);
          const [bx, by] = evalTorso(x, y);
          let nx = wx * headFollow + bx * (1 - headFollow);
          let ny = wy * headFollow + by * (1 - headFollow);

          const swayX =
            phys.hairBack1 * 0.92 * Math.pow(t, 1.32) +
            phys.hairBack2 * 0.68 * Math.pow(t, 2.25);
          const windWave =
            Math.sin(phys.time * 2.1 - t * 3.8 + side * 1.35) *
            6.2 *
            Math.pow(t, 1.35) *
            settings.hairPhysics;
          const volumeSpread =
            side * (Math.abs(phys.hairBack1) * 0.14 + breath * 4.5) * Math.pow(t, 1.1);
          const arcY = -Math.min(18, (swayX * swayX) * 0.0014) * t;

          dst[i * 2] = nx + swayX + windWave + volumeSpread;
          dst[i * 2 + 1] = ny + arcY;
        }
        layer.uploadDeformedPositions();
      }
    }

    // ------------------------------------------------------------------
    // 8. CAT EARS & BUNS (11_ear_L, 12_ear_R) + STAR CLIP (27_star_clip)
    // ------------------------------------------------------------------
    const deformEar = (layerId, sideSign, earSpring) => {
      const layer = this.renderer.getLayer(layerId);
      if (!layer) return;
      const src = layer.restPos;
      const dst = layer.deformedPos;
      const base = sideSign < 0 ? L.earLBase : L.earRBase;
      const earBendRad = sideSign * (-params.earMood * 0.14 + earSpring * 0.0068);
      const earSquashY = 1 + params.earMood * 0.05;

      for (let i = 0; i < layer.numVerts; i++) {
        const x = src[i * 2];
        const y = src[i * 2 + 1];

        let earWeight = smoothstep(156, 108, y);
        if (sideSign > 0) {
          const dStar = Math.hypot(x - 672, y - 188);
          earWeight *= smoothstep(42, 62, dStar);
        }

        let lx = x;
        let ly = y;
        if (earWeight > 0.001) {
          const scaledY = base.y + (ly - base.y) * (1 + (earSquashY - 1) * earWeight);
          const [ex, ey] = rotatePoint(lx, scaledY, base.x, base.y, earBendRad * earWeight);
          lx = ex;
          ly = ey;
        }

        const [hx, hy] = applyHead25D(lx, ly, -0.34, 0.075);
        const [wx, wy] = headToWorld(hx, hy);
        dst[i * 2] = wx;
        dst[i * 2 + 1] = wy;
      }
      layer.uploadDeformedPositions();
    };
    deformEar('11_ear_L', -1, phys.earL);
    deformEar('12_ear_R', 1, phys.earR);

    {
      const layer = this.renderer.getLayer('27_star_clip');
      if (layer) {
        const src = layer.restPos;
        const dst = layer.deformedPos;
        for (let i = 0; i < layer.numVerts; i++) {
          const x = src[i * 2];
          const y = src[i * 2 + 1];
          const charmT = smoothstep(232, 312, y);
          let lx = x;
          let ly = y;
          if (charmT > 0.001) {
            const swingX =
              phys.starCharm * 0.72 * Math.pow(charmT, 1.3) +
              Math.sin(phys.time * 2.8) * 1.8 * charmT * settings.outfitPhysics;
            lx += swingX;
            ly -= Math.min(8, swingX * swingX * 0.01) * charmT;
          }
          const [hx, hy] = applyHead25D(lx, ly, -0.34, 0.075);
          const [wx, wy] = headToWorld(hx, hy);
          dst[i * 2] = wx;
          dst[i * 2 + 1] = wy;
        }
        layer.uploadDeformedPositions();
      }
    }

    // ------------------------------------------------------------------
    // 9. AHOGE (13_ahoge)
    // ------------------------------------------------------------------
    {
      const layer = this.renderer.getLayer('13_ahoge');
      if (layer) {
        const src = layer.restPos;
        const dst = layer.deformedPos;
        const ahogeAngle = phys.ahoge * 0.0105 + params.earMood * 0.08;
        for (let i = 0; i < layer.numVerts; i++) {
          const x = src[i * 2];
          const y = src[i * 2 + 1];
          const t = smoothstep(124, 54, y);
          const [ax, ay] = rotatePoint(
            x,
            y,
            L.ahogeRoot.x,
            L.ahogeRoot.y,
            ahogeAngle * Math.pow(t, 0.85)
          );
          const [hx, hy] = applyHead25D(ax, ay, -0.05, 0.06);
          const [wx, wy] = headToWorld(hx, hy);
          dst[i * 2] = wx;
          dst[i * 2 + 1] = wy;
        }
        layer.uploadDeformedPositions();
      }
    }

    // ------------------------------------------------------------------
    // 10. FRONT SIDE LOCKS (24_hair_side_L, 25_hair_side_R)
    // ------------------------------------------------------------------
    const deformSideHair = (layerId, root, s1, s2, sideSign) => {
      const layer = this.renderer.getLayer(layerId);
      if (!layer) return;
      const src = layer.restPos;
      const dst = layer.deformedPos;
      for (let i = 0; i < layer.numVerts; i++) {
        const x = src[i * 2];
        const y = src[i * 2 + 1];
        const t = clamp((y - root.y) / 275, 0, 1);
        const [hx, hy] = applyHead25D(x, y, 0.28 * (1 - t * 0.45), 0.075);
        const [wx, wy] = headToWorld(hx, hy);
        const swayX =
          s1 * 0.85 * Math.pow(t, 1.35) +
          s2 * 0.55 * Math.pow(t, 2.2) +
          Math.sin(phys.time * 2.4 - t * 3.0 + sideSign) * 3.2 * t * settings.hairPhysics;
        const arcLift = -Math.min(12, swayX * swayX * 0.0025) * t;
        dst[i * 2] = wx + swayX;
        dst[i * 2 + 1] = wy + arcLift;
      }
      layer.uploadDeformedPositions();
    };
    deformSideHair('24_hair_side_L', L.sideHairLRoot, phys.hairSideL1, phys.hairSideL2, -1);
    deformSideHair('25_hair_side_R', L.sideHairRRoot, phys.hairSideR1, phys.hairSideR2, 1);

    // ------------------------------------------------------------------
    // 11. FACE BASE (14_face_base)
    // ------------------------------------------------------------------
    {
      const layer = this.renderer.getLayer('14_face_base');
      if (layer) {
        const src = layer.restPos;
        const dst = layer.deformedPos;
        const blushAmt = clamp(params.cheekBlush + phys.petGlow * 0.55, 0, 1);
        layer.tint = [1.0, 1.0 - blushAmt * 0.035, 1.0 - blushAmt * 0.04];

        for (let i = 0; i < layer.numVerts; i++) {
          const x = src[i * 2];
          const y = src[i * 2 + 1];
          const nxNorm = (x - L.faceCenter.x) / 82;
          const nyNorm = (y - L.faceCenter.y) / 102;
          const r2 = Math.min(1, nxNorm * nxNorm + nyNorm * nyNorm);
          const domeZ = 0.08 + 0.54 * (1 - r2);
          const chinDrop = smoothstep(268, 318, y) * params.mouthOpen * 2.8;
          const [hx, hy] = applyHead25D(x, y + chinDrop, domeZ, 0.085);
          const [wx, wy] = headToWorld(hx, hy);
          dst[i * 2] = wx;
          dst[i * 2 + 1] = wy;
        }
        layer.uploadDeformedPositions();
      }
    }

    // ------------------------------------------------------------------
    // 12. EYES (Left: 15..17b, Right: 18..20b)
    // ------------------------------------------------------------------
    const deformEyeGroup = (side) => {
      const isLeft = side === 'L';
      const eyeCenter = isLeft ? L.eyeL : L.eyeR;
      const rawOpen = isLeft ? params.eyeOpenL : params.eyeOpenR;
      const otherRawOpen = isLeft ? params.eyeOpenR : params.eyeOpenL;
      const openVal = clamp(rawOpen * phys.blinkFactor, 0, 1.18);
      const otherOpenVal = clamp(otherRawOpen * phys.blinkFactor, 0, 1.18);
      // Deliberate single-eye Wink: gently curve ONLY the closed eye into a cute crescent wink arc
      const winkSmileBoost =
        smoothstep(0.42, 0.08, openVal) * smoothstep(0.45, 0.85, otherOpenVal) * 0.56;
      const smile = clamp(params.eyeSmile + phys.petGlow * 0.45 + winkSmileBoost, 0, 1);

      const openOpacity = smoothstep(0.08, 0.26, openVal);
      const closedOpacity = 1.0 - smoothstep(0.14, 0.34, openVal);

      const closeY = eyeCenter.y + 1.5 - smile * 2.2;
      const lidScaleY = 0.10 + 0.90 * openVal;

      const gazeX = clamp(params.eyeBallX + phys.saccadeX, -1, 1) * 8.2;
      const gazeY = -clamp(params.eyeBallY + phys.saccadeY, -1, 1) * 5.2;

      const whiteId = isLeft ? '15_eye_L_white' : '18_eye_R_white';
      const irisId = isLeft ? '16_eye_L_iris' : '19_eye_R_iris';
      const lashId = isLeft ? '17_eye_L_lash' : '20_eye_R_lash';
      const closedId = isLeft ? '17b_eye_L_closed' : '20b_eye_R_closed';

      const white = this.renderer.getLayer(whiteId);
      if (white) {
        white.opacity = openOpacity;
        const src = white.restPos;
        const dst = white.deformedPos;
        for (let i = 0; i < white.numVerts; i++) {
          const x = src[i * 2];
          const y = src[i * 2 + 1];
          const dy = y - closeY;
          const factor = dy < 0 ? lidScaleY : 0.45 + 0.55 * lidScaleY;
          const ly = closeY + dy * factor;
          const [hx, hy] = applyHead25D(x, ly, 0.72, 0.09);
          const [wx, wy] = headToWorld(hx, hy);
          dst[i * 2] = wx;
          dst[i * 2 + 1] = wy;
        }
        white.uploadDeformedPositions();
      }

      const iris = this.renderer.getLayer(irisId);
      if (iris) {
        iris.opacity = openOpacity;
        const src = iris.restPos;
        const dst = iris.deformedPos;
        const pupilScale = openVal > 1.0 ? 1.0 - (openVal - 1.0) * 0.45 : 1.0;
        const irisSquashY = Math.min(1.0, 0.52 + 0.48 * openVal);
        for (let i = 0; i < iris.numVerts; i++) {
          const x = src[i * 2];
          const y = src[i * 2 + 1];
          const lx = eyeCenter.irisX + (x - eyeCenter.irisX) * pupilScale + gazeX;
          const ly =
            eyeCenter.irisY +
            (y - eyeCenter.irisY) * pupilScale * irisSquashY +
            gazeY +
            (1 - openVal) * 2.2;
          const [hx, hy] = applyHead25D(lx, ly, 0.75, 0.09);
          const [wx, wy] = headToWorld(hx, hy);
          dst[i * 2] = wx;
          dst[i * 2 + 1] = wy;
        }
        iris.uploadDeformedPositions();
      }

      const lash = this.renderer.getLayer(lashId);
      if (lash) {
        lash.opacity = openOpacity;
        const src = lash.restPos;
        const dst = lash.deformedPos;
        for (let i = 0; i < lash.numVerts; i++) {
          const x = src[i * 2];
          const y = src[i * 2 + 1];
          const dy = y - closeY;
          const nx = (x - eyeCenter.x) / 22;
          const arch = (1 - Math.min(1, nx * nx)) * (1 - openVal) * 2.0;
          const factor = dy < 0 ? lidScaleY : 0.45 + 0.55 * lidScaleY;
          const ly = closeY + dy * factor + arch;
          const [hx, hy] = applyHead25D(x, ly, 0.76, 0.09);
          const [wx, wy] = headToWorld(hx, hy);
          dst[i * 2] = wx;
          dst[i * 2 + 1] = wy;
        }
        lash.uploadDeformedPositions();
      }

      const closed = this.renderer.getLayer(closedId);
      if (closed) {
        closed.opacity = closedOpacity;
        const src = closed.restPos;
        const dst = closed.deformedPos;
        for (let i = 0; i < closed.numVerts; i++) {
          const x = src[i * 2];
          const y = src[i * 2 + 1];
          const nx = (x - eyeCenter.x) / 20;
          const lx = eyeCenter.x + (x - eyeCenter.x) * (1 + smile * 0.05);
          const smileArc = (smile - 0.5) * (1 - Math.min(1, nx * nx)) * -3.0;
          const ly = y - smile * 1.8 + smileArc;
          const [hx, hy] = applyHead25D(lx, ly, 0.76, 0.09);
          const [wx, wy] = headToWorld(hx, hy);
          dst[i * 2] = wx;
          dst[i * 2 + 1] = wy;
        }
        closed.uploadDeformedPositions();
      }
    };
    deformEyeGroup('L');
    deformEyeGroup('R');

    // ------------------------------------------------------------------
    // 13. EYEBROWS (21_eyebrow_L, 22_eyebrow_R)
    // ------------------------------------------------------------------
    const deformBrow = (layerId, center, browY, sideSign) => {
      const layer = this.renderer.getLayer(layerId);
      if (!layer) return;
      const src = layer.restPos;
      const dst = layer.deformedPos;
      const rotRad = sideSign * params.browAngle * -0.18;
      const liftY = -browY * 6.5;
      for (let i = 0; i < layer.numVerts; i++) {
        const x = src[i * 2];
        const y = src[i * 2 + 1];
        const [rx, ry] = rotatePoint(x, y + liftY, center.x, center.y + liftY, rotRad);
        const [hx, hy] = applyHead25D(rx, ry, 0.85, 0.09);
        const [wx, wy] = headToWorld(hx, hy);
        dst[i * 2] = wx;
        dst[i * 2 + 1] = wy;
      }
      layer.uploadDeformedPositions();
    };
    deformBrow('21_eyebrow_L', L.browL, params.browLY, -1);
    deformBrow('22_eyebrow_R', L.browR, params.browRY, 1);

    // ------------------------------------------------------------------
    // 14. MOUTH (23_mouth_neutral, 23b_mouth_open)
    // ------------------------------------------------------------------
    {
      const mOpen = clamp(params.mouthOpen, 0, 1);
      const mForm = clamp(params.mouthForm, -1, 1);

      const mNeutral = this.renderer.getLayer('23_mouth_neutral');
      if (mNeutral) {
        mNeutral.opacity = 1.0 - smoothstep(0.08, 0.28, mOpen);
        const src = mNeutral.restPos;
        const dst = mNeutral.deformedPos;
        for (let i = 0; i < mNeutral.numVerts; i++) {
          const x = src[i * 2];
          const y = src[i * 2 + 1];
          const nx = (x - L.mouth.x) / 13;
          const widthScale = 1 + mForm * 0.14;
          const lx = L.mouth.x + (x - L.mouth.x) * widthScale;
          const cornerCurve = -mForm * 2.6 * Math.min(1.4, nx * nx);
          const ly = y + cornerCurve + mOpen * 2.0;
          const [hx, hy] = applyHead25D(lx, ly, 0.78, 0.09);
          const [wx, wy] = headToWorld(hx, hy);
          dst[i * 2] = wx;
          dst[i * 2 + 1] = wy;
        }
        mNeutral.uploadDeformedPositions();
      }

      const mOpenLayer = this.renderer.getLayer('23b_mouth_open');
      if (mOpenLayer) {
        mOpenLayer.opacity = smoothstep(0.05, 0.24, mOpen);
        const src = mOpenLayer.restPos;
        const dst = mOpenLayer.deformedPos;
        const scaleY = 0.34 + 0.80 * mOpen;
        const scaleX = 0.94 + mForm * 0.16;
        for (let i = 0; i < mOpenLayer.numVerts; i++) {
          const x = src[i * 2];
          const y = src[i * 2 + 1];
          const lx = L.mouth.x + (x - L.mouth.x) * scaleX;
          const ly = L.mouth.openAnchorY + (y - L.mouth.openAnchorY) * scaleY;
          const [hx, hy] = applyHead25D(lx, ly, 0.78, 0.09);
          const [wx, wy] = headToWorld(hx, hy);
          dst[i * 2] = wx;
          dst[i * 2 + 1] = wy;
        }
        mOpenLayer.uploadDeformedPositions();
      }
    }

    // ------------------------------------------------------------------
    // 15. FRONT BANGS (26_hair_bangs)
    // ------------------------------------------------------------------
    {
      const layer = this.renderer.getLayer('26_hair_bangs');
      if (layer) {
        const src = layer.restPos;
        const dst = layer.deformedPos;
        for (let i = 0; i < layer.numVerts; i++) {
          const x = src[i * 2];
          const y = src[i * 2 + 1];
          const tipT = smoothstep(145, 295, y);
          const side = (x - CENTER_X) / 115;
          const zDepth = 0.28 + 0.64 * tipT;
          const bounceX =
            phys.bangs * 0.62 * Math.pow(tipT, 1.35) +
            Math.sin(phys.time * 2.5 + side * 2.2) * 1.4 * tipT * settings.hairPhysics;
          const [hx, hy] = applyHead25D(x + bounceX, y, zDepth, 0.08);
          const [wx, wy] = headToWorld(hx, hy);
          dst[i * 2] = wx;
          dst[i * 2 + 1] = wy;
        }
        layer.uploadDeformedPositions();
      }
    }

    // ------------------------------------------------------------------
    // 16. Full-Body Articulated Bone Gizmo Skeleton (for Mesh Debug View)
    // ------------------------------------------------------------------
    const [liveHeadTopX, liveHeadTopY] = headToWorld(L.headCenter.x, 118);
    const [liveEarLX, liveEarLY] = headToWorld(465, 92);
    const [liveEarRX, liveEarRY] = headToWorld(687, 92);
    const [liveTailMidX, liveTailMidY] = evalPelvis(530 + phys.tail1 * 0.5, 960);
    const [liveTailTipX, liveTailTipY] = evalPelvis(
      415 + phys.tail1 * 0.85 + phys.tail2 * 0.65,
      1195
    );

    const J = this.joints;
    this.boneLines = [
      // Spine: Pelvis -> Waist -> Neck -> Head
      livePelvisX, livePelvisY, liveWaistX, liveWaistY,
      liveWaistX, liveWaistY, liveNeckX, liveNeckY,
      liveNeckX, liveNeckY, liveHeadTopX, liveHeadTopY,
      // Head -> Ears
      liveHeadTopX, liveHeadTopY, liveEarLX, liveEarLY,
      liveHeadTopX, liveHeadTopY, liveEarRX, liveEarRY,
      // Articulated Left Arm: Waist -> Shoulder -> Elbow -> Wrist -> Hand
      liveWaistX, liveWaistY, J.shoulderL.x, J.shoulderL.y,
      J.shoulderL.x, J.shoulderL.y, J.elbowL.x, J.elbowL.y,
      J.elbowL.x, J.elbowL.y, J.wristL.x, J.wristL.y,
      J.wristL.x, J.wristL.y, J.handL.x, J.handL.y,
      // Articulated Right Arm: Waist -> Shoulder -> Elbow -> Wrist -> Hand
      liveWaistX, liveWaistY, J.shoulderR.x, J.shoulderR.y,
      J.shoulderR.x, J.shoulderR.y, J.elbowR.x, J.elbowR.y,
      J.elbowR.x, J.elbowR.y, J.wristR.x, J.wristR.y,
      J.wristR.x, J.wristR.y, J.handR.x, J.handR.y,
      // Hips -> Ankles
      livePelvisX, livePelvisY, liveHipLX, liveHipLY,
      liveHipLX, liveHipLY, L.ankleL.x, L.ankleL.y,
      livePelvisX, livePelvisY, liveHipRX, liveHipRY,
      liveHipRX, liveHipRY, L.ankleR.x, L.ankleR.y,
      // Tail chain
      livePelvisX, livePelvisY, liveTailMidX, liveTailMidY,
      liveTailMidX, liveTailMidY, liveTailTipX, liveTailTipY,
      // Live 5-finger articulated bones (when Track 2 is active!)
      ...fingerBoneLines,
    ];
  }
}
