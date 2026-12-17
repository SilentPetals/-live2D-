/**
 * Hakimi Live2D Studio — Multi-Chain 2nd-Order Spring-Damper Physics,
 * Auto-Blink, Breathing, Micro-Saccades, and Cute Cat-Ear Twitch Engine.
 */

class Spring1D {
  constructor(stiffness = 80, damping = 8, limit = 100) {
    this.x = 0;
    this.v = 0;
    this.stiffness = stiffness;
    this.damping = damping;
    this.limit = limit;
  }

  step(target, dt, impulse = 0) {
    const force = (target - this.x) * this.stiffness - this.v * this.damping + impulse;
    this.v += force * dt;
    this.x += this.v * dt;
    if (this.x > this.limit) {
      this.x = this.limit;
      this.v *= -0.25;
    } else if (this.x < -this.limit) {
      this.x = -this.limit;
      this.v *= -0.25;
    }
    return this.x;
  }

  kick(dv) {
    this.v += dv;
  }
}

export class PhysicsEngine {
  constructor() {
    this.time = 0;
    this.waistPhase = 0;
    this.tailPhase = 0;

    // Velocity tracking of driver inputs
    this.prevHeadX = 0;
    this.prevHeadY = 0;
    this.prevHeadZ = 0;
    this.prevHipX = 0;
    this.prevArmL = 0;
    this.prevArmR = 0;

    // Hair chains
    this.hairBack1 = new Spring1D(42, 5.2, 75);
    this.hairBack2 = new Spring1D(26, 3.8, 95);
    this.hairSideL1 = new Spring1D(55, 6.0, 50);
    this.hairSideL2 = new Spring1D(34, 4.4, 65);
    this.hairSideR1 = new Spring1D(55, 6.0, 50);
    this.hairSideR2 = new Spring1D(34, 4.4, 65);
    this.bangs = new Spring1D(92, 8.2, 26);

    // Cat ears & ahoge
    this.earL = new Spring1D(135, 9.5, 32);
    this.earR = new Spring1D(135, 9.5, 32);
    this.ahoge = new Spring1D(110, 5.4, 42);
    this.starCharm = new Spring1D(64, 4.6, 36);

    // Cat tail (2-stage curved follow-through)
    this.tail1 = new Spring1D(36, 4.2, 85);
    this.tail2 = new Spring1D(22, 3.1, 110);

    // Swallowtail coat-tails & skirt & sleeves
    this.coatL1 = new Spring1D(44, 5.0, 72);
    this.coatL2 = new Spring1D(28, 3.6, 95);
    this.coatR1 = new Spring1D(44, 5.0, 72);
    this.coatR2 = new Spring1D(28, 3.6, 95);
    this.skirt = new Spring1D(68, 7.2, 38);
    this.sleeveL = new Spring1D(56, 6.2, 42);
    this.sleeveR = new Spring1D(56, 6.2, 42);

    // Auto blink scheduler
    this.blinkTimer = 2.4;
    this.blinkProgress = -1; // -1 = idle, 0..1 = active blink
    this.blinkDuration = 0.19;
    this.doubleBlinkQueued = false;

    // Auto ear twitch scheduler
    this.earTwitchTimer = 3.8;
    this.earTwitchL = 0;
    this.earTwitchR = 0;

    // Micro-saccade eye wander (subtle natural life)
    this.saccadeTimer = 1.6;
    this.saccadeTargetX = 0;
    this.saccadeTargetY = 0;
    this.saccadeX = 0;
    this.saccadeY = 0;

    // Interactive petting / wag boosts
    this.petGlow = 0;
    this.wagBoost = 0;

    // Output snapshot consumed by Rig
    this.out = {
      time: 0,
      breath: 0.5,
      waistSwayX: 0,
      waistSwayRoll: 0,
      waistBobY: 0,
      blinkFactor: 1,
      saccadeX: 0,
      saccadeY: 0,
      hairBack1: 0,
      hairBack2: 0,
      hairSideL1: 0,
      hairSideL2: 0,
      hairSideR1: 0,
      hairSideR2: 0,
      bangs: 0,
      earL: 0,
      earR: 0,
      ahoge: 0,
      starCharm: 0,
      tail1: 0,
      tail2: 0,
      tailWavePhase: 0,
      coatL1: 0,
      coatL2: 0,
      coatR1: 0,
      coatR2: 0,
      skirt: 0,
      sleeveL: 0,
      sleeveR: 0,
      petGlow: 0,
    };
  }

  triggerEarTwitch(side = 'both', strength = 1.0) {
    if (side === 'left' || side === 'both') {
      this.earL.kick(-195 * strength);
    }
    if (side === 'right' || side === 'both') {
      this.earR.kick(195 * strength);
    }
    this.ahoge.kick((Math.random() > 0.5 ? 1 : -1) * 145 * strength);
  }

  triggerTailWag(strength = 1.0) {
    this.wagBoost = Math.min(2.2, this.wagBoost + 1.35 * strength);
    this.tail1.kick(140 * strength);
    this.tail2.kick(-110 * strength);
  }

  triggerPet() {
    this.petGlow = 1.0;
    this.triggerEarTwitch('both', 1.25);
    this.triggerTailWag(0.95);
    this.bangs.kick(65);
  }

  triggerBlink() {
    this.blinkProgress = 0;
    this.blinkDuration = 0.18;
  }

  update(dtRaw, params, settings, exprConfig) {
    const dt = Math.min(Math.max(dtRaw, 0.001), 0.04);
    this.time += dt;

    // Decay interactive boosts
    this.petGlow = Math.max(0, this.petGlow - dt * 0.85);
    this.wagBoost = Math.max(0, this.wagBoost - dt * 0.65);

    // 1. Breathing cycle (smooth sinusoidal, ~3.8s per cycle)
    const breathVal = settings.autoBreath
      ? 0.5 + 0.5 * Math.sin(this.time * 1.65 - Math.PI * 0.5)
      : params.breath;

    // 2. Waist sway oscillator (mirrors BV1bMCtzXEyx waist amplitude & speed)
    const waistSpeed = Math.max(0.05, settings.waistSpeed);
    const waistAmp = settings.waistAmp;
    this.waistPhase += dt * 1.22 * waistSpeed;
    const rawSway = Math.sin(this.waistPhase);
    const waistSwayX = rawSway * 16.5 * waistAmp;
    const waistSwayRoll = Math.sin(this.waistPhase - 0.35) * 3.1 * waistAmp; // degrees
    const waistBobY = Math.abs(rawSway) * 4.2 * waistAmp;

    // 3. Auto blink
    let blinkFactor = 1.0;
    if (settings.autoBlink && exprConfig.autoBlink) {
      if (this.blinkProgress >= 0) {
        this.blinkProgress += dt / this.blinkDuration;
        if (this.blinkProgress >= 1.0) {
          this.blinkProgress = -1;
          if (this.doubleBlinkQueued) {
            this.doubleBlinkQueued = false;
            this.blinkTimer = 0.14;
          } else {
            this.blinkTimer = 2.4 + Math.random() * 3.4;
            this.doubleBlinkQueued = Math.random() < 0.22;
          }
        } else {
          // Fast close (0..0.38), soft open (0.38..1.0)
          const p = this.blinkProgress;
          if (p < 0.38) {
            const k = p / 0.38;
            blinkFactor = 1.0 - k * k;
          } else {
            const k = (p - 0.38) / 0.62;
            blinkFactor = k * (2 - k);
          }
        }
      } else {
        this.blinkTimer -= dt;
        if (this.blinkTimer <= 0) {
          this.blinkProgress = 0;
          this.blinkDuration = 0.16 + Math.random() * 0.06;
        }
      }
    } else {
      this.blinkProgress = -1;
    }

    // 4. Auto periodic cute cat-ear twitch
    if (settings.autoEarTwitch) {
      this.earTwitchTimer -= dt;
      if (this.earTwitchTimer <= 0) {
        this.earTwitchTimer = 3.2 + Math.random() * 4.6;
        const r = Math.random();
        const side = r < 0.42 ? 'left' : r < 0.84 ? 'right' : 'both';
        this.triggerEarTwitch(side, 0.72 + Math.random() * 0.38);
      }
    }

    // 5. Micro-saccades (subtle idle eye life)
    this.saccadeTimer -= dt;
    if (this.saccadeTimer <= 0) {
      this.saccadeTimer = 1.2 + Math.random() * 2.4;
      this.saccadeTargetX = (Math.random() - 0.5) * 0.14;
      this.saccadeTargetY = (Math.random() - 0.5) * 0.10;
    }
    const sacLerp = 1 - Math.exp(-dt * 9);
    this.saccadeX += (this.saccadeTargetX - this.saccadeX) * sacLerp;
    this.saccadeY += (this.saccadeTargetY - this.saccadeY) * sacLerp;

    // 6. Compute driver velocities for inertia forces
    const headX = params.angleX;
    const headY = params.angleY;
    const headZ = params.angleZ + waistSwayRoll * 0.55;
    const hipX = params.bodyAngleX * 1.45 + waistSwayX;
    const armLAng = (params.armLShoulder || 0) + (params.armLElbow || 0);
    const armRAng = (params.armRShoulder || 0) + (params.armRElbow || 0);

    const dHeadX = (headX - this.prevHeadX) / dt;
    const dHeadY = (headY - this.prevHeadY) / dt;
    const dHeadZ = (headZ - this.prevHeadZ) / dt;
    const dHipX = (hipX - this.prevHipX) / dt;
    const dArmL = (armLAng - this.prevArmL) / dt;
    const dArmR = (armRAng - this.prevArmR) / dt;

    this.prevHeadX = headX;
    this.prevHeadY = headY;
    this.prevHeadZ = headZ;
    this.prevHipX = hipX;
    this.prevArmL = armLAng;
    this.prevArmR = armRAng;

    const hairScale = settings.hairPhysics;
    const outfitScale = settings.outfitPhysics;
    const earScale = settings.earBounce;
    const tailScale = settings.tailWag * (exprConfig.tailBoost || 1.0) * (1.0 + this.wagBoost);

    // Subtle ambient breeze
    const breeze =
      (Math.sin(this.time * 1.15) * 0.65 + Math.sin(this.time * 2.7 + 1.2) * 0.35) *
      4.5;

    // Hair springs driven by gravity (roll) + inertial head/hip acceleration
    const hairGravity = -headZ * 0.95 - waistSwayRoll * 1.3;
    const hairImpulse = (-dHeadX * 0.42 - dHipX * 1.1 - dHeadZ * 0.5) * hairScale;

    const hb1 = this.hairBack1.step(
      (hairGravity + breeze * 0.8) * hairScale,
      dt,
      hairImpulse
    );
    const hb2 = this.hairBack2.step(hb1 * 1.22 + breeze * 0.6 * hairScale, dt, -dHipX * 0.5 * hairScale);

    const hsL1 = this.hairSideL1.step(
      (hairGravity * 0.72 + breeze * 0.55) * hairScale,
      dt,
      (-dHeadX * 0.35 - dHeadZ * 0.6 - dHipX * 0.55) * hairScale
    );
    const hsL2 = this.hairSideL2.step(hsL1 * 1.15, dt, 0);

    const hsR1 = this.hairSideR1.step(
      (hairGravity * 0.72 + breeze * 0.45) * hairScale,
      dt,
      (-dHeadX * 0.35 - dHeadZ * 0.6 - dHipX * 0.55) * hairScale
    );
    const hsR2 = this.hairSideR2.step(hsR1 * 1.15, dt, 0);

    const bangsVal = this.bangs.step(
      (-headZ * 0.32 + breeze * 0.18) * hairScale,
      dt,
      (-dHeadX * 0.25 - dHeadZ * 0.35) * hairScale
    );

    // Cat ears, ahoge, and dangling star charm
    const earLVal = this.earL.step(
      (-headZ * 0.22 - Math.max(0, -headX) * 0.12) * earScale,
      dt,
      (-dHeadZ * 0.75 + dHeadY * 0.35) * earScale
    );
    const earRVal = this.earR.step(
      (-headZ * 0.22 + Math.max(0, headX) * 0.12) * earScale,
      dt,
      (-dHeadZ * 0.75 - dHeadY * 0.35) * earScale
    );
    const ahogeVal = this.ahoge.step(
      (-headZ * 0.85 + Math.sin(this.time * 2.3) * 2.2) * earScale,
      dt,
      (-dHeadX * 0.55 - dHeadZ * 1.15 - dHipX * 0.85) * earScale
    );
    const charmVal = this.starCharm.step(
      (-headZ * 0.75 + breeze * 0.5) * outfitScale,
      dt,
      (-dHeadX * 0.45 - dHeadZ * 0.9 - dHipX * 0.9) * outfitScale
    );

    // Cat tail organic wagging + inertia
    const tailFreq = 2.05 + this.wagBoost * 2.1 + (exprConfig.tailBoost > 1.3 ? 1.15 : 0);
    this.tailPhase += dt * tailFreq;
    const tailTarget =
      (Math.sin(this.tailPhase) * 24 + Math.sin(this.tailPhase * 0.5 + 0.7) * 8) *
        tailScale -
      waistSwayX * 0.9 * outfitScale;
    const t1 = this.tail1.step(tailTarget, dt, -dHipX * 1.45 * Math.max(0.3, settings.tailWag));
    const t2 = this.tail2.step(t1 * 1.18 + Math.cos(this.tailPhase) * 14 * tailScale, dt, 0);

    // Swallowtail coat-tails, skirt, flared sleeves
    const coatTargetL = (-waistSwayRoll * 2.2 + breeze * 0.95) * outfitScale;
    const coatTargetR = (-waistSwayRoll * 2.2 + breeze * 0.85) * outfitScale;
    const cL1 = this.coatL1.step(coatTargetL, dt, -dHipX * 1.45 * outfitScale);
    const cL2 = this.coatL2.step(cL1 * 1.24 + breeze * 0.65 * outfitScale, dt, 0);
    const cR1 = this.coatR1.step(coatTargetR, dt, -dHipX * 1.45 * outfitScale);
    const cR2 = this.coatR2.step(cR1 * 1.24 + breeze * 0.65 * outfitScale, dt, 0);

    const skirtVal = this.skirt.step(
      (-waistSwayRoll * 1.35 + breeze * 0.25) * outfitScale,
      dt,
      -dHipX * 0.95 * outfitScale
    );

    const slvL = this.sleeveL.step(
      (-waistSwayRoll * 1.4 + breeze * 0.45) * outfitScale,
      dt,
      (-dHipX * 1.1 - dArmL * 0.35) * outfitScale
    );
    const slvR = this.sleeveR.step(
      (-waistSwayRoll * 1.4 + breeze * 0.45) * outfitScale,
      dt,
      (-dHipX * 1.1 + dArmR * 0.35) * outfitScale
    );

    this.out.time = this.time;
    this.out.breath = breathVal;
    this.out.waistSwayX = waistSwayX;
    this.out.waistSwayRoll = waistSwayRoll;
    this.out.waistBobY = waistBobY;
    this.out.blinkFactor = blinkFactor;
    this.out.saccadeX = this.saccadeX;
    this.out.saccadeY = this.saccadeY;
    this.out.hairBack1 = hb1;
    this.out.hairBack2 = hb2;
    this.out.hairSideL1 = hsL1;
    this.out.hairSideL2 = hsL2;
    this.out.hairSideR1 = hsR1;
    this.out.hairSideR2 = hsR2;
    this.out.bangs = bangsVal;
    this.out.earL = earLVal;
    this.out.earR = earRVal;
    this.out.ahoge = ahogeVal;
    this.out.starCharm = charmVal;
    this.out.tail1 = t1;
    this.out.tail2 = t2;
    this.out.tailWavePhase = this.tailPhase;
    this.out.coatL1 = cL1;
    this.out.coatL2 = cL2;
    this.out.coatR1 = cR1;
    this.out.coatR2 = cR2;
    this.out.skirt = skirtVal;
    this.out.sleeveL = slvL;
    this.out.sleeveR = slvR;
    this.out.petGlow = this.petGlow;

    return this.out;
  }
}
