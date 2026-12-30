/**
 * Hakimi Live2D Studio — Main Application Controller (v2: 34 Layers + 2-Bone Arm IK + Gestures)
 *
 * Orchestrates asset loading, WebGL2 mesh renderer, spring physics,
 * hierarchical 2.5D rig with articulated arms, analytical 2-Bone IK hand dragging,
 * starlight particles, expression/gesture choreography, and Studio workbench UI.
 *
 * Exposes `window.hakimiStudio` for Stage 4 MediaPipe Face + Hand tracking integration.
 */

import {
  LAYER_SPECS,
  CAMERA_PRESETS,
  DEFAULT_PHYSICS,
  DEFAULT_PARAMS,
  EXPRESSIONS,
  GESTURES,
  CATEGORY_COLORS,
  HAND_SPRITE_SIGNS,
  FINGER_KEYS,
  FINGER_LABELS,
  FINGER_PRESETS,
  createDefaultHandState,
} from './config.js';
import { WebGLMeshRenderer } from './meshEngine.js';
import { PhysicsEngine } from './physics.js';
import { Live2DRig } from './rig.js';
import { StarlightParticles } from './particles.js';
import { Live2DTracker } from './tracker.js';

const PHYSICS_SLIDER_DEFS = [
  { key: 'waistAmp',      label: '腰部摆动幅度',      min: 0, max: 2.2, step: 0.05 },
  { key: 'waistSpeed',    label: '腰部摆动速度',      min: 0.2, max: 2.4, step: 0.05 },
  { key: 'hairPhysics',   label: '头发飘动物理',      min: 0, max: 2.2, step: 0.05 },
  { key: 'tailWag',       label: '猫尾摇摆幅度',      min: 0, max: 2.4, step: 0.05 },
  { key: 'earBounce',     label: '猫耳 & 呆毛弹性',   min: 0, max: 2.2, step: 0.05 },
  { key: 'outfitPhysics', label: '燕尾 / 广袖 / 裙摆', min: 0, max: 2.2, step: 0.05 },
];

const FEATURE_TOGGLE_DEFS = [
  { key: 'exprLinkGesture', label: '表情联动手势' },
  { key: 'pinHandPose',     label: '锁定拖手姿势' },
  { key: 'starParticles',   label: '星光特效' },
  { key: 'autoBlink',       label: '自动眨眼' },
  { key: 'autoBreath',      label: '自动呼吸' },
  { key: 'autoEarTwitch',   label: '随机抖猫耳' },
];

const PARAM_SLIDER_DEFS = [
  // Articulated arms right at the top for fast access
  { key: 'armLShoulder', label: '左肩抬臂 (ArmLSh)',   min: -25, max: 125, step: 1, unit: '°' },
  { key: 'armLElbow',    label: '左肘弯曲 (ArmLEl)',   min: -90, max: 148, step: 1, unit: '°' },
  { key: 'armLWrist',    label: '左手腕摆动 (ArmLWr)', min: -45, max: 45,  step: 1, unit: '°' },
  { key: 'armRShoulder', label: '右肩抬臂 (ArmRSh)',   min: -25, max: 125, step: 1, unit: '°' },
  { key: 'armRElbow',    label: '右肘弯曲 (ArmREl)',   min: -90, max: 148, step: 1, unit: '°' },
  { key: 'armRWrist',    label: '右手腕摆动 (ArmRWr)', min: -45, max: 45,  step: 1, unit: '°' },
  // Head & body & face
  { key: 'angleX',     label: '头部水平转角 (AngleX)', min: -30, max: 30,  step: 0.5, unit: '°' },
  { key: 'angleY',     label: '头部仰俯角 (AngleY)',   min: -30, max: 30,  step: 0.5, unit: '°' },
  { key: 'angleZ',     label: '头部歪头角 (AngleZ)',   min: -30, max: 30,  step: 0.5, unit: '°' },
  { key: 'bodyAngleX', label: '身体左右转向 (BodyX)',  min: -15, max: 15,  step: 0.5, unit: '°' },
  { key: 'bodyAngleZ', label: '身体倾斜 (BodyZ)',      min: -12, max: 12,  step: 0.5, unit: '°' },
  { key: 'eyeOpenL',   label: '左眼开合 (EyeL)',       min: 0,   max: 1.15, step: 0.01 },
  { key: 'eyeOpenR',   label: '右眼开合 (EyeR)',       min: 0,   max: 1.15, step: 0.01 },
  { key: 'eyeSmile',   label: '眯眼笑意 (EyeSmile)',   min: 0,   max: 1,   step: 0.01 },
  { key: 'eyeBallX',   label: '视线水平 (EyeBallX)',   min: -1,  max: 1,   step: 0.02 },
  { key: 'eyeBallY',   label: '视线垂直 (EyeBallY)',   min: -1,  max: 1,   step: 0.02 },
  { key: 'browLY',     label: '左眉高低 (BrowLY)',     min: -1,  max: 1,   step: 0.02 },
  { key: 'browRY',     label: '右眉高低 (BrowRY)',     min: -1,  max: 1,   step: 0.02 },
  { key: 'browAngle',  label: '眉毛情绪 (BrowAngle)',  min: -1,  max: 1,   step: 0.02 },
  { key: 'mouthOpen',  label: '张嘴幅度 (MouthOpen)',  min: 0,   max: 1,   step: 0.01 },
  { key: 'mouthForm',  label: '嘴角微笑/鼓嘴 (Form)',  min: -1,  max: 1,   step: 0.02 },
  { key: 'earMood',    label: '猫耳情绪 (竖起/飞机耳)', min: -1, max: 1,   step: 0.02 },
  { key: 'breath',     label: '手动呼吸 (Breath)',     min: 0,   max: 1,   step: 0.01 },
];

const AUTO_GESTURE_CYCLE = ['idle', 'wave', 'cheek', 'cheer', 'hips', 'shy'];

function lerp(a, b, t) {
  return a + (b - a) * t;
}

function loadImage(url) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => resolve(img);
    img.onerror = (e) => reject(new Error(`Failed to load ${url}: ${e}`));
    img.src = url;
  });
}

class HakimiStudioApp {
  constructor() {
    this.stageEl = document.getElementById('stage-container');
    this.glCanvas = document.getElementById('gl-canvas');
    this.bgParticlesCanvas = document.getElementById('bg-particles');
    this.fgParticlesCanvas = document.getElementById('fg-particles');

    this.renderer = new WebGLMeshRenderer(this.glCanvas);
    this.physics = new PhysicsEngine();
    this.rig = new Live2DRig(this.renderer);
    this.particles = new StarlightParticles(this.bgParticlesCanvas, this.fgParticlesCanvas);

    // State
    this.viewMode = 'stage'; // 'stage' | 'mesh' | 'wireframe'
    this.driverMode = 'mouse'; // 'mouse' | 'auto' | 'manual' | 'tracking'
    this.currentExpr = 'neutral';
    this.currentGesture = 'idle';
    this.highlightLayerId = null;

    this.settings = { ...DEFAULT_PHYSICS };
    this.params = { ...DEFAULT_PARAMS };
    this.manualParams = { ...DEFAULT_PARAMS };
    this.externalTracking = null;
    this.externalHandTracking = null; // Stage 4 MediaPipe Hands hook

    // Interactive 2-Bone IK hand drag & pin state
    this.hoverHand = null; // 'L' | 'R' | null
    this.dragHand = null;  // 'L' | 'R' | null
    this.activeDragIK = { L: null, R: null };
    this.pinnedHands = { L: null, R: null };

    // Dual-Track Hand & Independent 5-Finger state (live + smooth target!)
    this.activeHandTarget = 'both'; // 'L' | 'R' | 'both'
    this.handStates = {
      L: createDefaultHandState(),
      R: createDefaultHandState(),
    };
    this.targetHandStates = {
      L: createDefaultHandState(),
      R: createDefaultHandState(),
    };
    this.fingerSliderEls = {};
    this.handSignBtns = {};
    this.fingerPresetBtns = {};

    // Camera state
    this.camera = { ...CAMERA_PRESETS.full };
    this.targetCamera = { ...CAMERA_PRESETS.full };
    this.cameraAnimating = false;

    // Pointer / camera drag & multi-touch pinch state
    this.mouseNorm = { x: 0, y: 0, inside: false };
    this._touchGazeTimer = null;
    this.dragState = {
      active: false,
      moved: false,
      pointerId: null,
      startX: 0,
      startY: 0,
      lastX: 0,
      lastY: 0,
    };
    this.activePointers = new Map();
    this.pinchState = { active: false, lastDist: 0, lastMidX: 0, lastMidY: 0 };
    this.lastTouchTap = { time: 0, x: 0, y: 0 };

    // Mobile responsive panel state
    this.mobilePanelOpen = false;
    this.mobilePanelExpanded = false;
    this._mobileMQ = window.matchMedia('(max-width: 900px), (max-height: 540px) and (orientation: landscape)');
    this._landscapeDrawerMQ = window.matchMedia(
      '(max-width: 900px) and (orientation: landscape), (max-height: 540px) and (orientation: landscape)'
    );

    // FPS counter
    this.lastFrameTime = performance.now();
    this.fpsAccum = 0;
    this.fpsFrames = 0;

    // UI references
    this.paramSliderEls = {};
    this.physicsSliderEls = {};
    this.toggleChipEls = {};
    this.telemetry = {
      dock: document.getElementById('telemetry-dock'),
      dockDot: document.getElementById('dock-dot'),
      dockTitle: document.getElementById('dock-title'),
      dockTag: document.getElementById('dock-tag'),
      wireframeWrap: document.getElementById('wireframe-wrap'),
      wireframeCanvas: document.getElementById('wireframe-canvas'),
      barYaw: document.getElementById('bar-yaw'),
      valYaw: document.getElementById('val-yaw'),
      barPitch: document.getElementById('bar-pitch'),
      valPitch: document.getElementById('val-pitch'),
      barEye: document.getElementById('bar-eye'),
      valEye: document.getElementById('val-eye'),
      barMouth: document.getElementById('bar-mouth'),
      valMouth: document.getElementById('val-mouth'),
      fpsBadge: document.getElementById('fps-badge'),
    };

    // Stage 4 Offline MediaPipe Face + Dual-Hand + Option 1B Pose Tracker
    this.hideTrackingDock = false;
    this._trackingStorageKey = 'hakimi_studio_tracking_v1';
    this.tracker = new Live2DTracker({
      wireframeCanvas: this.telemetry.wireframeCanvas,
      onFaceFrame: (faceData) => {
        this.externalTracking = faceData;
      },
      onHandFrame: (handData) => {
        this._applyExternalHandTracking(handData, false);
      },
      onStatusChange: (st) => this._syncTrackingUI(st),
      onSettingsChange: () => this._saveTrackingSettings(),
    });
    this._lastHandUISyncMs = 0;
  }

  _loadTrackingSettings() {
    try {
      const raw = localStorage.getItem(this._trackingStorageKey);
      if (!raw) return;
      const saved = JSON.parse(raw);
      if (saved && typeof saved === 'object') {
        if (typeof saved.hideTrackingDock === 'boolean') {
          this.hideTrackingDock = saved.hideTrackingDock;
        }
        if (saved.tracker && typeof saved.tracker === 'object') {
          this.tracker.importSettings(saved.tracker);
        }
      }
    } catch (err) {
      console.warn('[HakimiStudio] Failed to load saved tracking settings:', err);
    }
    this._syncTrackingControlsFromState();
  }

  _saveTrackingSettings() {
    try {
      const payload = {
        v: 1,
        hideTrackingDock: this.hideTrackingDock,
        tracker: this.tracker.exportSettings(),
      };
      localStorage.setItem(this._trackingStorageKey, JSON.stringify(payload));
    } catch (err) {
      // Ignore storage quota or private-mode failures
    }
  }

  _syncTrackingControlsFromState() {
    const t = this.tracker;
    const setSlider = (sliderId, valId, val, fmt) => {
      const sl = document.getElementById(sliderId);
      const sp = document.getElementById(valId);
      if (sl) sl.value = val;
      if (sp) sp.textContent = fmt(val);
    };

    setSlider('slider-track-blink', 'val-track-blink', t.blinkSensitivity, (v) => `${v.toFixed(2)}x`);
    setSlider('slider-hand-lift', 'val-hand-lift', t.handLiftOffset, (v) => `${v >= 0 ? '+' : ''}${Math.round(v)}`);
    setSlider('slider-hand-gain', 'val-hand-gain', t.handRangeGain, (v) => `${v.toFixed(2)}x`);
    setSlider('slider-track-smooth', 'val-track-smooth', t.smoothing, (v) => v.toFixed(2));
    setSlider('slider-track-sens', 'val-track-sens', t.sensitivity, (v) => `${v.toFixed(2)}x`);

    document.getElementById('btn-track-mirror')?.classList.toggle('on', t.mirror);
    const privBtn = document.getElementById('btn-track-privacy');
    if (privBtn) {
      privBtn.classList.toggle('on', t.privacyWireframe);
      privBtn.textContent = t.privacyWireframe ? '🕶️ 隐私线框' : '👁️ 淡化底图';
    }
    document.querySelectorAll('#track-hand-mode-group .seg-full-btn').forEach((b) =>
      b.classList.toggle('active', b.dataset.htmode === t.handTrackMode)
    );
    document.querySelectorAll('#wink-assist-group .wink-seg-btn').forEach((b) =>
      b.classList.toggle('active', b.dataset.wink === t.winkAssist)
    );

    this._syncDockVisibility();
    this._syncTrackingUI({
      status: t.status,
      statusText: t.statusText,
      errorMessage: t.errorMessage,
      delegate: t.delegateUsed,
      handTrackingEnabled: t.handTrackingEnabled,
      handLoading: t._handLoading,
      poseAssistEnabled: t.poseAssistEnabled,
      poseLoading: t._poseLoading,
      glassesMode: t.glassesMode,
      linkedBlink: t.linkedBlink,
      winkAssist: t.winkAssist,
      wideFOV: t.wideFOV,
      cameras: t.cameras,
      selectedDeviceId: t.selectedDeviceId,
      stats: t.stats,
    });
  }

  async init() {
    this._buildUI();
    this._bindEvents();
    this._loadTrackingSettings();

    const loadingFill = document.getElementById('loading-bar-fill');
    const loadingMeta = document.getElementById('loading-meta');
    const loadingOverlay = document.getElementById('loading-overlay');

    try {
      const cacheBust = `?v=${Date.now()}`;
      const [metaRes, handsMetaRes] = await Promise.all([
        fetch(`../assets/layers_meta.json${cacheBust}`),
        fetch(`../assets/hands/hands_meta.json${cacheBust}`),
      ]);
      if (!metaRes.ok) throw new Error(`HTTP ${metaRes.status} loading layers_meta.json`);
      const meta = await metaRes.json();
      const handsMeta = handsMetaRes.ok ? await handsMetaRes.json() : null;

      // Count total images (34 body/head layers + 9 hand sprites + 12 dual-side 5-finger parts)
      const spriteEntries = handsMeta ? Object.entries(handsMeta.sprites) : [];
      const rig5Parts = [];
      if (handsMeta?.rig5) {
        for (const faceKey of ['palm', 'back']) {
          const rInfo = handsMeta.rig5[faceKey];
          rig5Parts.push({ faceKey, part: 'base', file: rInfo.base });
          for (const fk of FINGER_KEYS) {
            rig5Parts.push({ faceKey, part: fk, file: rInfo.fingers[fk].file });
          }
        }
      }

      let loaded = 0;
      const total = LAYER_SPECS.length + spriteEntries.length + rig5Parts.length;
      const onLoaded = (label) => {
        loaded++;
        const pct = Math.round((loaded / total) * 100);
        loadingFill.style.width = `${pct}%`;
        loadingMeta.textContent = `${loaded} / ${total} (${label})`;
      };

      const [images, spriteImages, rig5Images] = await Promise.all([
        Promise.all(
          LAYER_SPECS.map(async (spec) => {
            const info = meta.layers[spec.id];
            if (!info) throw new Error(`Missing layer in layers_meta.json: ${spec.id}`);
            const img = await loadImage(`../assets/layers/${info.file}${cacheBust}`);
            onLoaded(spec.label);
            return { spec, info, img };
          })
        ),
        Promise.all(
          spriteEntries.map(async ([sid, sInfo]) => {
            const img = await loadImage(`${sInfo.file}${cacheBust}`);
            onLoaded(`手型·${sInfo.label}`);
            return { sid, sInfo, img };
          })
        ),
        Promise.all(
          rig5Parts.map(async (entry) => {
            const img = await loadImage(`${entry.file}${cacheBust}`);
            onLoaded(`五指·${entry.faceKey}/${entry.part}`);
            return { ...entry, img };
          })
        ),
      ]);

      for (const { spec, info, img } of images) {
        this.renderer.addLayer(spec, info.bbox, img);
      }

      // Register Dual-Track Hand sub-layers directly BEFORE each forearm sleeve so wrists stay tucked inside cuffs!
      if (handsMeta) {
        const spriteTextures = new Map();
        let refSpriteImg = null;
        for (const { sid, img } of spriteImages) {
          spriteTextures.set(sid, this.renderer.uploadTexture(img));
          if (!refSpriteImg) refSpriteImg = img;
        }

        const rig5ImgMap = new Map();
        for (const r of rig5Images) {
          rig5ImgMap.set(`${r.faceKey}:${r.part}`, r.img);
        }

        for (const side of ['L', 'R']) {
          const pref = side === 'L' ? '09' : '10';
          const beforeId = `${pref}b_forearm_${side}`;
          const parentHandId = `${pref}c_hand_${side}`;

          // Track 1 dynamic sprite layer (256x256, hot-swaps among all 9 textures!)
          if (refSpriteImg) {
            const sprLayer = this.renderer.insertLayerBefore(
              beforeId,
              {
                id: `${pref}c_sprite_${side}`,
                label: `${side === 'L' ? '左' : '右'}手型差分`,
                category: 'arm',
                cols: 8,
                rows: 8,
                pad: 0,
                canvasW: 256,
                canvasH: 256,
                noAlphaPrune: true,
                internal: true,
                parentHandId,
              },
              [16, 4, 240, 252],
              refSpriteImg
            );
            sprLayer.visible = false;
          }

          // Track 2A: PALM-FRONT exact Z-order (base -> pinky, ring, middle, index -> thumb ON TOP!)
          const palmOrder = ['base', 'pinky', 'ring', 'middle', 'index', 'thumb'];
          for (const part of palmOrder) {
            const img = rig5ImgMap.get(`palm:${part}`);
            if (!img) continue;
            const isFinger = part !== 'base';
            const l = this.renderer.insertLayerBefore(
              beforeId,
              {
                id: `${pref}c_rig5_palm_${part}_${side}`,
                label: `${side === 'L' ? '左' : '右'}掌心·${part}`,
                category: 'arm',
                cols: isFinger ? 6 : 8,
                rows: isFinger ? 10 : 8,
                pad: 0,
                canvasW: 384,
                canvasH: 384,
                internal: true,
                parentHandId,
              },
              [0, 0, 384, 384],
              img
            );
            l.visible = false;
          }

          // Track 2B: BACK-OF-HAND exact Z-order (5 fingers FIRST -> back base ON TOP so curled fingers hide behind dorsum!)
          const backOrder = ['pinky', 'ring', 'middle', 'index', 'thumb', 'base'];
          for (const part of backOrder) {
            const img = rig5ImgMap.get(`back:${part}`);
            if (!img) continue;
            const isFinger = part !== 'base';
            const l = this.renderer.insertLayerBefore(
              beforeId,
              {
                id: `${pref}c_rig5_back_${part}_${side}`,
                label: `${side === 'L' ? '左' : '右'}手背·${part}`,
                category: 'arm',
                cols: isFinger ? 6 : 8,
                rows: isFinger ? 10 : 8,
                pad: 0,
                canvasW: 384,
                canvasH: 384,
                internal: true,
                parentHandId,
              },
              [0, 0, 384, 384],
              img
            );
            l.visible = false;
          }
        }

        this.rig.setHandAssets(handsMeta, spriteTextures);
      }

      this._buildPartsList();
      this._syncHandUI();
      loadingOverlay.classList.add('hidden');

      // Clean external API (Stage 4 Face + 21-Keypoint Hand Tracking & scripting)
      window.hakimiStudio = {
        setViewMode: (m) => this.setViewMode(m),
        setCamera: (preset) => this.setCameraPreset(preset),
        setDriverMode: (m) => this.setDriverMode(m),
        setExpression: (id) => this.setExpression(id),
        setGesture: (id) => this.setGesture(id),
        setBackground: (cls) => this.setBackground(cls),
        setHandMode: (side, mode) => this.setHandMode(side, mode),
        setHandSign: (side, signId) => this.setHandSign(side, signId),
        setHandFacing: (side, facing) => this.setHandFacing(side, facing),
        setFingerState: (side, st) => this.setFingerState(side, st),
        applyFingerPreset: (side, presetId) => this.applyFingerPreset(side, presetId),
        setTrackingInput: (data) => {
          this.externalTracking = data;
          if (data) this.setDriverMode('tracking');
        },
        setHandTracking: (handData) => {
          this._applyExternalHandTracking(handData, true);
        },
        startCameraTracking: () => {
          this.setDriverMode('tracking');
          return this.tracker.startCamera();
        },
        startDemoTracking: (withHands = true) => {
          this.setDriverMode('tracking');
          return this.tracker.startDemoSimulation(withHands);
        },
        stopTracking: () => this.tracker.stop(),
        setHideTrackingDock: (hide) => this.setHideTrackingDock(hide),
        tracker: this.tracker,
        dragHandTo: (side, mx, my, pin = true) => {
          const sol = this.rig.solveArmIK(side, mx, my);
          if (pin) {
            this.pinnedHands[side] = sol;
          } else {
            this.activeDragIK[side] = sol;
          }
          return sol;
        },
        releaseHands: () => this.releaseHands(),
        triggerPet: () => this.triggerPet(),
        triggerEarTwitch: () => this.physics.triggerEarTwitch('both', 1.2),
        triggerTailWag: () => this.physics.triggerTailWag(1.2),
        renderer: this.renderer,
        rig: this.rig,
        params: this.params,
        settings: this.settings,
        handStates: this.handStates,
      };

      this.lastFrameTime = performance.now();
      requestAnimationFrame((t) => this._tick(t));
    } catch (err) {
      console.error(err);
      loadingMeta.textContent = `加载失败: ${err.message}`;
    }
  }

  _buildUI() {
    // 1. Expressions grid
    const exprGrid = document.getElementById('expr-grid');
    exprGrid.innerHTML = '';
    for (const [id, expr] of Object.entries(EXPRESSIONS)) {
      const btn = document.createElement('button');
      btn.className = `expr-btn${id === this.currentExpr ? ' active' : ''}`;
      btn.dataset.expr = id;
      btn.innerHTML = `<span class="expr-icon">${expr.icon}</span><span>${expr.name}</span>`;
      btn.addEventListener('click', () => this.setExpression(id));
      exprGrid.appendChild(btn);
    }

    // 2. Gestures grid (6 articulated arm/hand presets)
    const gestureGrid = document.getElementById('gesture-grid');
    gestureGrid.innerHTML = '';
    for (const [id, g] of Object.entries(GESTURES)) {
      const btn = document.createElement('button');
      btn.className = `gesture-btn${id === this.currentGesture ? ' active' : ''}`;
      btn.dataset.gesture = id;
      btn.innerHTML = `<span class="g-icon">${g.icon}</span><span>${g.name}</span>`;
      btn.addEventListener('click', () => this.setGesture(id));
      gestureGrid.appendChild(btn);
    }

    // 3. Physics sliders
    const physContainer = document.getElementById('physics-sliders');
    physContainer.innerHTML = '';
    for (const def of PHYSICS_SLIDER_DEFS) {
      const item = document.createElement('div');
      item.className = 'slider-item';
      const val = this.settings[def.key];
      item.innerHTML = `
        <div class="slider-top">
          <span class="slider-label">${def.label}</span>
          <span class="slider-val" id="pval-${def.key}">${val.toFixed(2)}</span>
        </div>
        <input type="range" min="${def.min}" max="${def.max}" step="${def.step}" value="${val}" />
      `;
      const input = item.querySelector('input');
      const valSpan = item.querySelector('.slider-val');
      input.addEventListener('input', () => {
        const v = parseFloat(input.value);
        this.settings[def.key] = v;
        valSpan.textContent = v.toFixed(2);
      });
      this.physicsSliderEls[def.key] = { input, valSpan };
      physContainer.appendChild(item);
    }

    // 4. Feature toggles
    const toggleContainer = document.getElementById('feature-toggles');
    toggleContainer.innerHTML = '';
    for (const def of FEATURE_TOGGLE_DEFS) {
      const chip = document.createElement('div');
      chip.className = `toggle-chip${this.settings[def.key] ? ' on' : ''}`;
      chip.dataset.toggle = def.key;
      chip.innerHTML = `<span>${def.label}</span><span class="toggle-dot"></span>`;
      chip.addEventListener('click', () => {
        this.settings[def.key] = !this.settings[def.key];
        chip.classList.toggle('on', this.settings[def.key]);
        if (def.key === 'pinHandPose' && !this.settings.pinHandPose) {
          this.pinnedHands.L = null;
          this.pinnedHands.R = null;
        }
      });
      this.toggleChipEls[def.key] = chip;
      toggleContainer.appendChild(chip);
    }

    // 5. Direct Live2D parameter sliders
    const paramContainer = document.getElementById('param-sliders');
    paramContainer.innerHTML = '';
    for (const def of PARAM_SLIDER_DEFS) {
      const item = document.createElement('div');
      item.className = 'slider-item';
      const val = this.manualParams[def.key];
      const unit = def.unit || '';
      item.innerHTML = `
        <div class="slider-top">
          <span class="slider-label">${def.label}</span>
          <span class="slider-val">${val.toFixed(def.step >= 0.5 ? 1 : 2)}${unit}</span>
        </div>
        <input type="range" min="${def.min}" max="${def.max}" step="${def.step}" value="${val}" />
      `;
      const input = item.querySelector('input');
      const valSpan = item.querySelector('.slider-val');
      input.addEventListener('input', () => {
        if (this.driverMode !== 'manual') {
          Object.assign(this.manualParams, this.params);
          this.setDriverMode('manual');
        }
        const v = parseFloat(input.value);
        this.manualParams[def.key] = v;
        valSpan.textContent = `${v.toFixed(def.step >= 0.5 ? 1 : 2)}${unit}`;
        if (def.key === 'breath') {
          this.settings.autoBreath = false;
        }
      });
      this.paramSliderEls[def.key] = { input, valSpan, def };
      paramContainer.appendChild(item);
    }

    // 6. Dual-Track Hand & 5-Finger Studio Controls (Tab 2: pane-hands)
    const hsGrid = document.getElementById('handsign-grid');
    if (hsGrid) {
      hsGrid.innerHTML = '';
      for (const s of HAND_SPRITE_SIGNS) {
        const btn = document.createElement('button');
        btn.className = 'handsign-btn';
        btn.dataset.sign = s.id;
        btn.innerHTML = `<span class="hs-icon">${s.icon}</span><span>${s.label}</span>`;
        btn.addEventListener('click', () => {
          this.setHandMode(this.activeHandTarget, 'sprite');
          this.setHandSign(this.activeHandTarget, s.id);
        });
        this.handSignBtns[s.id] = btn;
        hsGrid.appendChild(btn);
      }
    }

    const fpGrid = document.getElementById('finger-preset-grid');
    if (fpGrid) {
      fpGrid.innerHTML = '';
      for (const p of FINGER_PRESETS) {
        const btn = document.createElement('button');
        btn.className = 'fpreset-btn';
        btn.dataset.fpreset = p.id;
        btn.innerHTML = `<span class="fp-icon">${p.icon}</span><span>${p.label}</span>`;
        btn.addEventListener('click', () => {
          this.setHandMode(this.activeHandTarget, 'rig5');
          this.applyFingerPreset(this.activeHandTarget, p.id);
        });
        this.fingerPresetBtns[p.id] = btn;
        fpGrid.appendChild(btn);
      }
    }

    const fSliders = document.getElementById('finger-sliders');
    if (fSliders) {
      fSliders.innerHTML = '';
      for (const fk of FINGER_KEYS) {
        const item = document.createElement('div');
        item.className = 'slider-item';
        item.innerHTML = `
          <div class="slider-top">
            <span class="slider-label">${FINGER_LABELS[fk]}</span>
            <span class="slider-val">0%</span>
          </div>
          <input type="range" min="0" max="1" step="0.02" value="0" />
        `;
        const input = item.querySelector('input');
        const valSpan = item.querySelector('.slider-val');
        input.addEventListener('input', () => {
          const v = parseFloat(input.value);
          valSpan.textContent = `${Math.round(v * 100)}%`;
          this.setHandMode(this.activeHandTarget, 'rig5');
          this.setFingerState(this.activeHandTarget, { [fk]: v });
        });
        this.fingerSliderEls[fk] = { input, valSpan };
        fSliders.appendChild(item);
      }

      // Finger splay / spread slider
      const spItem = document.createElement('div');
      spItem.className = 'slider-item';
      spItem.innerHTML = `
        <div class="slider-top">
          <span class="slider-label">五指张合度 (Spread)</span>
          <span class="slider-val">0.00</span>
        </div>
        <input type="range" min="-0.6" max="1.0" step="0.02" value="0" />
      `;
      const spInput = spItem.querySelector('input');
      const spSpan = spItem.querySelector('.slider-val');
      spInput.addEventListener('input', () => {
        const v = parseFloat(spInput.value);
        spSpan.textContent = v.toFixed(2);
        this.setHandMode(this.activeHandTarget, 'rig5');
        this.setFingerState(this.activeHandTarget, { spread: v });
      });
      this.fingerSliderEls.spread = { input: spInput, valSpan: spSpan };
      fSliders.appendChild(spItem);
    }
  }

  _buildPartsList() {
    const list = document.getElementById('parts-list');
    list.innerHTML = '';
    const reversed = [...this.renderer.layers].filter((l) => !l.internal).reverse();
    for (const layer of reversed) {
      const c = CATEGORY_COLORS[layer.category] || [0.6, 0.8, 1.0, 1];
      const cssCol = `rgb(${Math.round(c[0] * 255)}, ${Math.round(c[1] * 255)}, ${Math.round(c[2] * 255)})`;
      const row = document.createElement('div');
      row.className = 'part-row';
      row.dataset.layerId = layer.id;
      row.innerHTML = `
        <button class="part-eye" title="切换显示/隐藏">👁</button>
        <span class="part-swatch" style="background:${cssCol}"></span>
        <span class="part-name">${layer.label}</span>
        <span class="part-id">${layer.id}</span>
      `;
      const eyeBtn = row.querySelector('.part-eye');
      const toggleVis = () => {
        if (layer.spec.handSlot) {
          const s = layer.spec.handSlot;
          const next = !this.rig.handSlotVisible[s];
          this.rig.handSlotVisible[s] = next;
          layer.visible = next;
          row.classList.toggle('dimmed', !next);
          eyeBtn.textContent = next ? '👁' : '✕';
        } else {
          layer.visible = !layer.visible;
          row.classList.toggle('dimmed', !layer.visible);
          eyeBtn.textContent = layer.visible ? '👁' : '✕';
        }
      };
      row.addEventListener('click', toggleVis);
      row.addEventListener('mouseenter', () => {
        this.highlightLayerId = layer.id;
      });
      row.addEventListener('mouseleave', () => {
        if (this.highlightLayerId === layer.id) this.highlightLayerId = null;
      });
      list.appendChild(row);
    }
  }

  _hitTestHand(mx, my, isTouch = false) {
    const dL = Math.hypot(mx - this.rig.joints.handL.x, my - this.rig.joints.handL.y);
    const dR = Math.hypot(mx - this.rig.joints.handR.x, my - this.rig.joints.handR.y);
    const hitRadius = isTouch ? 112 : 78; // larger grab area for fingertips on touch screens
    if (dL <= hitRadius && dL <= dR) return 'L';
    if (dR <= hitRadius) return 'R';
    return null;
  }

  _bindEvents() {
    const handleStageResize = () => {
      this.renderer.resize();
      this.particles.resize();
    };
    window.addEventListener('resize', handleStageResize);
    window.addEventListener('orientationchange', handleStageResize);
    if (typeof ResizeObserver === 'function' && this.stageEl) {
      this._stageResizeObserver = new ResizeObserver(handleStageResize);
      this._stageResizeObserver.observe(this.stageEl);
    }

    document.querySelectorAll('#view-mode-group .seg-btn, #mobile-view-mode-group .seg-btn').forEach((btn) => {
      btn.addEventListener('click', () => this.setViewMode(btn.dataset.view));
    });

    document.querySelectorAll('#camera-group .seg-btn').forEach((btn) => {
      btn.addEventListener('click', () => this.setCameraPreset(btn.dataset.cam));
    });

    document.querySelectorAll('#bg-group .bg-dot, #mobile-bg-group .bg-dot').forEach((dot) => {
      dot.addEventListener('click', () => this.setBackground(dot.dataset.bg));
    });

    // Mobile drawer / bottom-sheet controls
    document.getElementById('btn-mobile-panel')?.addEventListener('click', () => {
      this.setMobilePanelOpen(!this.mobilePanelOpen);
    });
    document.getElementById('btn-mobile-panel-close')?.addEventListener('click', (e) => {
      // Restore focus only on keyboard activation (detail === 0), not touch/mouse tap
      this.setMobilePanelOpen(false, e.detail === 0);
    });
    document.getElementById('sidebar-backdrop')?.addEventListener('click', () => {
      this.setMobilePanelOpen(false, false);
    });
    const toggleSheetExpand = () => {
      if (!this.mobilePanelOpen) {
        this.setMobilePanelOpen(true);
      } else {
        this.setMobilePanelExpanded(!this.mobilePanelExpanded);
      }
    };
    document.getElementById('btn-mobile-sheet-expand')?.addEventListener('click', toggleSheetExpand);
    document.getElementById('btn-mobile-sheet-grab')?.addEventListener('click', toggleSheetExpand);

    // Vertical swipe gesture on mobile bottom-sheet header (swipe up = expand, swipe down = half/close)
    const sheetHeader = document.getElementById('mobile-sheet-header');
    if (sheetHeader) {
      let swipeStartY = null;
      let swipePointerId = null;
      sheetHeader.addEventListener('pointerdown', (e) => {
        if (this._landscapeDrawerMQ.matches) return;
        if (e.target.closest('button')) return;
        swipeStartY = e.clientY;
        swipePointerId = e.pointerId;
      });
      sheetHeader.addEventListener('pointerup', (e) => {
        if (swipeStartY === null || e.pointerId !== swipePointerId) return;
        const dy = e.clientY - swipeStartY;
        swipeStartY = null;
        swipePointerId = null;
        if (dy < -32) {
          this.setMobilePanelExpanded(true);
        } else if (dy > 36) {
          if (this.mobilePanelExpanded) {
            this.setMobilePanelExpanded(false);
          } else {
            this.setMobilePanelOpen(false, false);
          }
        }
      });
      sheetHeader.addEventListener('pointercancel', () => {
        swipeStartY = null;
        swipePointerId = null;
      });
    }

    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape' && this.mobilePanelOpen && this._mobileMQ.matches) {
        this.setMobilePanelOpen(false, true);
      }
    });

    const syncBreakpoint = () => this._syncMobilePanelState();
    this._mobileMQ.addEventListener?.('change', syncBreakpoint);
    this._landscapeDrawerMQ.addEventListener?.('change', syncBreakpoint);
    this._syncMobilePanelState();

    document.querySelectorAll('#sidebar-tabs .tab-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        const tab = btn.dataset.tab;
        document.querySelectorAll('#sidebar-tabs .tab-btn').forEach((b) => {
          const isActive = b === btn;
          b.classList.toggle('active', isActive);
          b.setAttribute('aria-selected', String(isActive));
        });
        document.querySelectorAll('.tab-pane').forEach((p) =>
          p.classList.toggle('active', p.id === `pane-${tab}`)
        );
        if (tab !== 'parts') this.highlightLayerId = null;
      });
    });

    document.querySelectorAll('#driver-mode-group .mode-btn').forEach((btn) => {
      btn.addEventListener('click', () => this.setDriverMode(btn.dataset.driver));
    });

    // Stage 4 Offline Webcam Tracking Panel bindings
    document.getElementById('btn-cam-toggle')?.addEventListener('click', () => {
      if (this.tracker.running) {
        this.tracker.stop();
      } else {
        this.setDriverMode('tracking');
        this.tracker.startCamera();
      }
    });

    document.getElementById('btn-cam-demo')?.addEventListener('click', () => {
      if (this.tracker.simulating) {
        this.tracker.stop();
      } else {
        this.setDriverMode('tracking');
        this.tracker.startDemoSimulation(this.tracker.handTrackingEnabled);
      }
    });

    document.getElementById('btn-track-hands')?.addEventListener('click', () => {
      this.tracker.setHandTrackingEnabled(!this.tracker.handTrackingEnabled);
    });

    document.getElementById('btn-track-pose')?.addEventListener('click', () => {
      this.tracker.setPoseAssistEnabled(!this.tracker.poseAssistEnabled);
    });

    document.querySelectorAll('#track-hand-mode-group .seg-full-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        this.tracker.setHandTrackMode(btn.dataset.htmode);
        document.querySelectorAll('#track-hand-mode-group .seg-full-btn').forEach((b) =>
          b.classList.toggle('active', b.dataset.htmode === this.tracker.handTrackMode)
        );
        this._saveTrackingSettings();
      });
    });

    document.getElementById('btn-track-calibrate')?.addEventListener('click', () => {
      this.tracker.calibrateNeutral();
    });

    document.getElementById('btn-track-calib-close')?.addEventListener('click', () => {
      this.tracker.startClosedEyeCalibration(1200);
    });

    document.getElementById('btn-track-reset-eye')?.addEventListener('click', () => {
      this.tracker.resetEyeCalibration();
      this._saveTrackingSettings();
    });

    document.getElementById('btn-track-glasses')?.addEventListener('click', () => {
      this.tracker.setGlassesMode(!this.tracker.glassesMode);
      this._saveTrackingSettings();
    });

    document.getElementById('btn-track-linked-blink')?.addEventListener('click', () => {
      this.tracker.setLinkedBlink(!this.tracker.linkedBlink);
      this._saveTrackingSettings();
    });

    document.querySelectorAll('#wink-assist-group .wink-seg-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        this.tracker.setWinkAssist(btn.dataset.wink);
        this._saveTrackingSettings();
      });
    });

    document.getElementById('btn-track-wide')?.addEventListener('click', () => {
      this.tracker.setWideFOV(!this.tracker.wideFOV);
      this._saveTrackingSettings();
    });

    document.getElementById('select-camera-device')?.addEventListener('change', (e) => {
      this.tracker.setCameraDevice(e.target.value);
      this._saveTrackingSettings();
    });

    document.getElementById('slider-track-blink')?.addEventListener('input', (e) => {
      const v = parseFloat(e.target.value);
      this.tracker.setBlinkSensitivity(v);
      const valEl = document.getElementById('val-track-blink');
      if (valEl) valEl.textContent = `${v.toFixed(2)}x`;
      this._saveTrackingSettings();
    });

    document.getElementById('slider-hand-lift')?.addEventListener('input', (e) => {
      const v = parseFloat(e.target.value);
      this.tracker.setHandLiftOffset(v);
      const valEl = document.getElementById('val-hand-lift');
      if (valEl) valEl.textContent = `${v >= 0 ? '+' : ''}${Math.round(v)}`;
      this._saveTrackingSettings();
    });

    document.getElementById('slider-hand-gain')?.addEventListener('input', (e) => {
      const v = parseFloat(e.target.value);
      this.tracker.setHandRangeGain(v);
      const valEl = document.getElementById('val-hand-gain');
      if (valEl) valEl.textContent = `${v.toFixed(2)}x`;
      this._saveTrackingSettings();
    });

    document.getElementById('btn-track-mirror')?.addEventListener('click', (e) => {
      this.tracker.setMirror(!this.tracker.mirror);
      e.currentTarget.classList.toggle('on', this.tracker.mirror);
      this._saveTrackingSettings();
    });

    document.getElementById('btn-track-privacy')?.addEventListener('click', (e) => {
      this.tracker.setPrivacyWireframe(!this.tracker.privacyWireframe);
      const btn = e.currentTarget;
      btn.classList.toggle('on', this.tracker.privacyWireframe);
      btn.textContent = this.tracker.privacyWireframe ? '🕶️ 隐私线框' : '👁️ 淡化底图';
      this._saveTrackingSettings();
    });

    document.getElementById('btn-track-hide-dock')?.addEventListener('click', () => {
      this.setHideTrackingDock(!this.hideTrackingDock);
      this._saveTrackingSettings();
    });

    document.getElementById('slider-track-smooth')?.addEventListener('input', (e) => {
      const v = parseFloat(e.target.value);
      this.tracker.setSmoothing(v);
      const valEl = document.getElementById('val-track-smooth');
      if (valEl) valEl.textContent = v.toFixed(2);
      this._saveTrackingSettings();
    });

    document.getElementById('slider-track-sens')?.addEventListener('input', (e) => {
      const v = parseFloat(e.target.value);
      this.tracker.setSensitivity(v);
      const valEl = document.getElementById('val-track-sens');
      if (valEl) valEl.textContent = `${v.toFixed(2)}x`;
      this._saveTrackingSettings();
    });

    // Privacy safeguard: always release webcam hardware tracks when closing/navigating away
    window.addEventListener('pagehide', () => this.tracker?.stop());
    window.addEventListener('beforeunload', () => this.tracker?.stop());

    document.getElementById('btn-release-hands').addEventListener('click', () => this.releaseHands());

    document.getElementById('btn-reset-physics').addEventListener('click', () => {
      Object.assign(this.settings, DEFAULT_PHYSICS);
      for (const [k, el] of Object.entries(this.physicsSliderEls)) {
        el.input.value = this.settings[k];
        el.valSpan.textContent = this.settings[k].toFixed(2);
      }
      for (const [k, chip] of Object.entries(this.toggleChipEls)) {
        chip.classList.toggle('on', Boolean(this.settings[k]));
      }
    });

    document.getElementById('btn-reset-params').addEventListener('click', () => {
      Object.assign(this.manualParams, DEFAULT_PARAMS);
      this.pinnedHands.L = null;
      this.pinnedHands.R = null;
      this.setExpression('neutral');
      this.setGesture('idle');
      this._syncParamSlidersFrom(this.manualParams);
    });

    document.getElementById('btn-show-all').addEventListener('click', () => {
      this.rig.handSlotVisible.L = true;
      this.rig.handSlotVisible.R = true;
      for (const layer of this.renderer.layers) {
        if (!layer.internal) layer.visible = true;
      }
      document.querySelectorAll('.part-row').forEach((r) => {
        r.classList.remove('dimmed');
        r.querySelector('.part-eye').textContent = '👁';
      });
    });
    document.getElementById('btn-hide-all').addEventListener('click', () => {
      this.rig.handSlotVisible.L = false;
      this.rig.handSlotVisible.R = false;
      for (const layer of this.renderer.layers) layer.visible = false;
      document.querySelectorAll('.part-row').forEach((r) => {
        r.classList.add('dimmed');
        r.querySelector('.part-eye').textContent = '✕';
      });
    });

    // Dual-Track Hand & 5-Finger UI events
    document.querySelectorAll('#hand-target-group .seg-full-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        this.activeHandTarget = btn.dataset.handTarget;
        this._syncHandUI();
      });
    });

    document.querySelectorAll('#hand-track-group .track-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        this.setHandMode(this.activeHandTarget, btn.dataset.track);
      });
    });

    document.querySelectorAll('#hand-facing-group .facing-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        this.setHandFacing(this.activeHandTarget, btn.dataset.facing);
      });
    });

    document.getElementById('btn-fingers-open')?.addEventListener('click', () => {
      this.applyFingerPreset(this.activeHandTarget, 'f5');
    });
    document.getElementById('btn-fingers-fist')?.addEventListener('click', () => {
      this.applyFingerPreset(this.activeHandTarget, 'f0');
    });
    document.getElementById('btn-hands-reset')?.addEventListener('click', () => {
      for (const s of ['L', 'R']) {
        this.targetHandStates[s] = createDefaultHandState();
        this.handStates[s] = createDefaultHandState();
      }
      this._syncHandUI();
    });

    document.querySelectorAll('#quick-arm-row .mini-pill').forEach((btn) => {
      btn.addEventListener('click', () => {
        // Raise arm into showcase pose while preserving current Track 2 finger rig if active!
        this.setGesture(btn.dataset.qgest, false);
      });
    });

    // Bottom floating action pill buttons
    document.getElementById('btn-pet').addEventListener('click', () => this.triggerPet());
    document.getElementById('btn-wave').addEventListener('click', () => {
      this.setGesture(this.currentGesture === 'wave' ? 'idle' : 'wave');
    });
    document.getElementById('btn-ear').addEventListener('click', () => {
      this.physics.triggerEarTwitch('both', 1.25);
    });
    document.getElementById('btn-tail').addEventListener('click', () => {
      this.physics.triggerTailWag(1.25);
    });
    document.getElementById('btn-blink').addEventListener('click', () => {
      this.physics.triggerBlink();
    });

    // Stage mouse/touch tracking, 2-Bone IK hand dragging, camera pan, two-finger pinch zoom, tap-to-pet/wag
    const clearTouchGazeTimer = () => {
      if (this._touchGazeTimer) {
        clearTimeout(this._touchGazeTimer);
        this._touchGazeTimer = null;
      }
    };

    const scheduleTouchGazeReset = () => {
      clearTouchGazeTimer();
      this._touchGazeTimer = setTimeout(() => {
        if (this.activePointers.size === 0 && !this.dragHand) {
          this.mouseNorm.inside = false;
        }
      }, 1200);
    };

    this.stageEl.addEventListener('pointermove', (e) => {
      const rect = this.stageEl.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return;

      if (this.activePointers.has(e.pointerId)) {
        this.activePointers.set(e.pointerId, {
          x: e.clientX,
          y: e.clientY,
          type: e.pointerType,
        });
      }

      // 0. Active two-finger pinch-to-zoom + two-finger pan
      if (this.pinchState.active && this.activePointers.size >= 2) {
        const pts = Array.from(this.activePointers.values());
        const p1 = pts[0];
        const p2 = pts[1];
        const dist = Math.hypot(p2.x - p1.x, p2.y - p1.y);
        const midX = (p1.x + p2.x) * 0.5;
        const midY = (p1.y + p2.y) * 0.5;

        if (this.pinchState.lastDist > 6 && dist > 6) {
          const prevMidSx = this.pinchState.lastMidX - rect.left;
          const prevMidSy = this.pinchState.lastMidY - rect.top;
          const midSx = midX - rect.left;
          const midSy = midY - rect.top;

          const mBefore = this.renderer.screenToMaster(prevMidSx, prevMidSy, this.camera);
          const scaleRatio = dist / this.pinchState.lastDist;
          this.camera.zoom = Math.min(4.6, Math.max(0.55, this.camera.zoom * scaleRatio));
          const mAfter = this.renderer.screenToMaster(midSx, midSy, this.camera);
          this.camera.focusX += mBefore.x - mAfter.x;
          this.camera.focusY += mBefore.y - mAfter.y;
          this.cameraAnimating = false;
        }

        this.pinchState.lastDist = dist;
        this.pinchState.lastMidX = midX;
        this.pinchState.lastMidY = midY;
        return;
      }

      const sx = e.clientX - rect.left;
      const sy = e.clientY - rect.top;
      this.mouseNorm.x = ((sx / rect.width) - 0.5) * 2;
      this.mouseNorm.y = ((sy / rect.height) - 0.5) * 2;
      this.mouseNorm.inside = true;
      if (e.pointerType === 'touch') clearTouchGazeTimer();

      const m = this.renderer.screenToMaster(sx, sy, this.camera);

      // 1. Active 2-Bone IK hand drag!
      if (this.dragHand) {
        const side = this.dragHand;
        const sol = this.rig.solveArmIK(side, m.x, m.y);
        this.activeDragIK[side] = sol;
        if (this.driverMode === 'manual') {
          this._applyArmSolTo(this.manualParams, side, sol);
          this._syncParamSlidersFrom(this.manualParams);
        }
        return;
      }

      // 2. Active single-pointer camera pan drag
      if (this.dragState.active && e.pointerId === this.dragState.pointerId) {
        const dx = e.clientX - this.dragState.lastX;
        const dy = e.clientY - this.dragState.lastY;
        const totalMove = Math.hypot(
          e.clientX - this.dragState.startX,
          e.clientY - this.dragState.startY
        );
        const moveThreshold = e.pointerType === 'touch' ? 8 : 5;
        if (totalMove > moveThreshold) {
          this.dragState.moved = true;
          this.stageEl.classList.add('dragging');
          const effZoom = this.renderer.getEffectiveZoom(this.camera);
          this.camera.focusX -= dx / effZoom;
          this.camera.focusY -= dy / effZoom;
          this.cameraAnimating = false;
        }
        this.dragState.lastX = e.clientX;
        this.dragState.lastY = e.clientY;
        return;
      }

      // 3. Hover detection for star-ring hand IK handles (mouse/pen only)
      if (e.pointerType !== 'touch') {
        this.hoverHand = this._hitTestHand(m.x, m.y, false);
        this.stageEl.classList.toggle('hand-hover', Boolean(this.hoverHand));
      }
    });

    this.stageEl.addEventListener('pointerleave', (e) => {
      if (e.pointerType === 'touch') return;
      this.mouseNorm.inside = false;
      this.hoverHand = null;
      this.stageEl.classList.remove('hand-hover');
      if (!this.dragHand) {
        this.dragState.active = false;
        this.dragState.pointerId = null;
        this.stageEl.classList.remove('dragging');
      }
    });

    this.stageEl.addEventListener('pointerdown', (e) => {
      if (e.target !== this.glCanvas && e.target !== this.stageEl) return;
      const rect = this.stageEl.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return;

      this.activePointers.set(e.pointerId, {
        x: e.clientX,
        y: e.clientY,
        type: e.pointerType,
      });

      try {
        this.stageEl.setPointerCapture?.(e.pointerId);
      } catch (_) {
        // ignore synthetic events without active pointer capture
      }

      // Second finger down -> switch cleanly to two-finger pinch-to-zoom & pan
      if (this.activePointers.size >= 2) {
        if (this.dragHand) {
          this.activeDragIK[this.dragHand] = null;
          this.dragHand = null;
          this.stageEl.classList.remove('hand-dragging');
        }
        this.dragState.active = false;
        this.dragState.moved = true;
        this.dragState.pointerId = null;
        this.stageEl.classList.remove('dragging');

        const pts = Array.from(this.activePointers.values());
        this.pinchState.active = true;
        this.pinchState.lastDist = Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y);
        this.pinchState.lastMidX = (pts[0].x + pts[1].x) * 0.5;
        this.pinchState.lastMidY = (pts[0].y + pts[1].y) * 0.5;
        this.cameraAnimating = false;
        return;
      }

      const sx = e.clientX - rect.left;
      const sy = e.clientY - rect.top;
      this.mouseNorm.x = ((sx / rect.width) - 0.5) * 2;
      this.mouseNorm.y = ((sy / rect.height) - 0.5) * 2;
      this.mouseNorm.inside = true;
      if (e.pointerType === 'touch') clearTouchGazeTimer();

      const m = this.renderer.screenToMaster(sx, sy, this.camera);

      // Check if grabbing Left or Right hand for 2-Bone IK dragging!
      const hitHand = this._hitTestHand(m.x, m.y, e.pointerType === 'touch');
      if (hitHand) {
        this.dragHand = hitHand;
        this.stageEl.classList.add('hand-dragging');
        const sol = this.rig.solveArmIK(hitHand, m.x, m.y);
        this.activeDragIK[hitHand] = sol;
        this.particles.spawnBurst(m.x, m.y, 6);
        return;
      }

      this.dragState.active = true;
      this.dragState.moved = false;
      this.dragState.pointerId = e.pointerId;
      this.dragState.startX = e.clientX;
      this.dragState.startY = e.clientY;
      this.dragState.lastX = e.clientX;
      this.dragState.lastY = e.clientY;
    });

    const finishPointer = (e, cancelled = false) => {
      this.activePointers.delete(e.pointerId);
      try {
        if (this.stageEl.hasPointerCapture?.(e.pointerId)) {
          this.stageEl.releasePointerCapture(e.pointerId);
        }
      } catch (_) {
        // ignore release errors
      }

      if (e.pointerType === 'touch' && this.activePointers.size === 0) {
        scheduleTouchGazeReset();
      }

      if (this.pinchState.active) {
        if (this.activePointers.size < 2) {
          this.pinchState.active = false;
          this.dragState.active = false;
          this.dragState.pointerId = null;
        }
        return;
      }

      // Release Hand IK drag
      if (this.dragHand) {
        const side = this.dragHand;
        const finalSol = this.activeDragIK[side];
        this.dragHand = null;
        this.stageEl.classList.remove('hand-dragging');
        if (!cancelled && this.settings.pinHandPose && finalSol) {
          this.pinnedHands[side] = { ...finalSol };
        } else {
          this.pinnedHands[side] = null;
        }
        this.activeDragIK[side] = null;
        return;
      }

      if (!this.dragState.active || e.pointerId !== this.dragState.pointerId) return;
      const wasTap = !cancelled && !this.dragState.moved;
      this.dragState.active = false;
      this.dragState.pointerId = null;
      this.stageEl.classList.remove('dragging');

      if (wasTap) {
        const rect = this.stageEl.getBoundingClientRect();
        const sx = e.clientX - rect.left;
        const sy = e.clientY - rect.top;
        if (sx >= 0 && sy >= 0 && sx <= rect.width && sy <= rect.height) {
          if (e.pointerType === 'touch') {
            const now = performance.now();
            const dtTap = now - this.lastTouchTap.time;
            const distTap = Math.hypot(e.clientX - this.lastTouchTap.x, e.clientY - this.lastTouchTap.y);
            if (dtTap > 0 && dtTap < 300 && distTap < 30) {
              this.lastTouchTap.time = 0;
              this.setCameraPreset('full');
              return;
            }
            this.lastTouchTap = { time: now, x: e.clientX, y: e.clientY };
          }
          this._handleStageTap(sx, sy);
        }
      }
    };

    window.addEventListener('pointerup', (e) => finishPointer(e, false));
    window.addEventListener('pointercancel', (e) => finishPointer(e, true));

    this.stageEl.addEventListener(
      'wheel',
      (e) => {
        e.preventDefault();
        const factor = Math.exp(-e.deltaY * 0.0012);
        this.camera.zoom = Math.min(4.6, Math.max(0.55, this.camera.zoom * factor));
        this.cameraAnimating = false;
      },
      { passive: false }
    );

    this.stageEl.addEventListener('dblclick', (e) => {
      if (e.target !== this.glCanvas && e.target !== this.stageEl) return;
      this.setCameraPreset('full');
    });
  }

  setMobilePanelOpen(open, restoreFocus = false) {
    this.mobilePanelOpen = Boolean(open);
    if (!this.mobilePanelOpen) {
      this.mobilePanelExpanded = false;
    }
    this._syncMobilePanelState();
    if (!this.mobilePanelOpen && restoreFocus && this._mobileMQ.matches) {
      document.getElementById('btn-mobile-panel')?.focus();
    }
  }

  setMobilePanelExpanded(expanded) {
    this.mobilePanelExpanded = Boolean(expanded);
    if (this.mobilePanelExpanded) {
      this.mobilePanelOpen = true;
    }
    this._syncMobilePanelState();
  }

  _syncMobilePanelState() {
    const appEl = document.getElementById('app');
    const toggleBtn = document.getElementById('btn-mobile-panel');
    const expandBtn = document.getElementById('btn-mobile-sheet-expand');
    const sidebar = document.getElementById('studio-sidebar');
    const isMobile = this._mobileMQ.matches;
    const isLandscapeDrawer = this._landscapeDrawerMQ.matches;

    if (appEl) {
      appEl.classList.toggle('mobile-panel-open', isMobile && this.mobilePanelOpen);
      appEl.classList.toggle(
        'mobile-panel-expanded',
        isMobile && !isLandscapeDrawer && this.mobilePanelOpen && this.mobilePanelExpanded
      );
    }

    if (toggleBtn) {
      toggleBtn.setAttribute('aria-expanded', String(isMobile && this.mobilePanelOpen));
      toggleBtn.setAttribute('aria-label', this.mobilePanelOpen ? '收起控制面板' : '打开控制面板');
    }

    if (expandBtn) {
      expandBtn.textContent = this.mobilePanelExpanded ? '⤡' : '⤢';
      expandBtn.setAttribute('aria-label', this.mobilePanelExpanded ? '恢复半屏面板' : '展开全屏面板');
    }

    if (sidebar) {
      if (isLandscapeDrawer && this.mobilePanelOpen) {
        sidebar.setAttribute('role', 'dialog');
        sidebar.setAttribute('aria-modal', 'true');
      } else {
        sidebar.removeAttribute('role');
        sidebar.removeAttribute('aria-modal');
      }
    }

    // Re-fit WebGL2 canvas during & after layout transition
    requestAnimationFrame(() => {
      this.renderer.resize();
      this.particles.resize();
    });
  }

  _applyArmSolTo(obj, side, sol) {
    if (!sol) return;
    if (side === 'L') {
      obj.armLShoulder = sol.shoulderDeg;
      obj.armLElbow = sol.elbowDeg;
      obj.armLWrist = sol.wristDeg;
    } else {
      obj.armRShoulder = sol.shoulderDeg;
      obj.armRElbow = sol.elbowDeg;
      obj.armRWrist = sol.wristDeg;
    }
  }

  _handleStageTap(sx, sy) {
    const m = this.renderer.screenToMaster(sx, sy, this.camera);
    if (m.y >= 40 && m.y <= 320 && Math.abs(m.x - 576) <= 180) {
      this.triggerPet(m.x, m.y);
      return;
    }
    if (m.x >= 320 && m.x <= 665 && m.y >= 700 && m.y <= 1260) {
      this.physics.triggerTailWag(1.35);
      this.particles.spawnBurst(m.x, m.y, 10);
      return;
    }
    this.physics.triggerBlink();
    this.particles.spawnBurst(m.x, m.y, 7);
  }

  triggerPet(mx = 576, my = 155) {
    this.physics.triggerPet();
    this.particles.spawnBurst(mx, my, 14);
  }

  releaseHands() {
    this.pinnedHands.L = null;
    this.pinnedHands.R = null;
    this.activeDragIK.L = null;
    this.activeDragIK.R = null;
    this.setGesture('idle');
    if (this.driverMode === 'manual') {
      this.manualParams.armLShoulder = 0;
      this.manualParams.armLElbow = 0;
      this.manualParams.armLWrist = 0;
      this.manualParams.armRShoulder = 0;
      this.manualParams.armRElbow = 0;
      this.manualParams.armRWrist = 0;
      this._syncParamSlidersFrom(this.manualParams);
    }
  }

  setViewMode(mode) {
    this.viewMode = mode;
    document.querySelectorAll('#view-mode-group .seg-btn, #mobile-view-mode-group .seg-btn').forEach((b) =>
      b.classList.toggle('active', b.dataset.view === mode)
    );
  }

  setCameraPreset(presetId) {
    const preset = CAMERA_PRESETS[presetId];
    if (!preset) return;
    this.targetCamera = { ...preset };
    this.cameraAnimating = true;
    document.querySelectorAll('#camera-group .seg-btn').forEach((b) =>
      b.classList.toggle('active', b.dataset.cam === presetId)
    );
  }

  setBackground(bgClass) {
    const appEl = document.getElementById('app');
    appEl.classList.remove('bg-starry', 'bg-gray', 'bg-checker', 'bg-green');
    appEl.classList.add(bgClass);
    document.querySelectorAll('#bg-group .bg-dot, #mobile-bg-group .bg-dot').forEach((d) =>
      d.classList.toggle('active', d.dataset.bg === bgClass)
    );
  }

  setDriverMode(mode) {
    const prev = this.driverMode;
    this.driverMode = mode;
    document.querySelectorAll('#driver-mode-group .mode-btn').forEach((b) =>
      b.classList.toggle('active', b.dataset.driver === mode)
    );
    const panel = document.getElementById('tracking-panel');
    if (panel) panel.classList.toggle('hidden', mode !== 'tracking');

    // Privacy guarantee: leaving tracking mode immediately stops webcam hardware tracks!
    if (prev === 'tracking' && mode !== 'tracking' && (this.tracker.running || this.tracker.simulating)) {
      this.tracker.stop();
    }
    this._syncDockVisibility();
  }

  setHideTrackingDock(hide) {
    this.hideTrackingDock = Boolean(hide);
    this._syncDockVisibility();
  }

  _syncDockVisibility() {
    const shouldHide = this.driverMode === 'tracking' && this.hideTrackingDock;
    if (this.telemetry.dock) {
      this.telemetry.dock.classList.toggle('hidden', shouldHide);
    }
    if (this.tracker) {
      this.tracker.setRenderWireframeEnabled(!shouldHide);
    }
    const btn = document.getElementById('btn-track-hide-dock');
    if (btn) {
      btn.classList.toggle('on', this.hideTrackingDock);
      btn.textContent = this.hideTrackingDock ? '👁️ 显示左下框' : '🙈 隐藏左下框';
    }
  }

  _applyExternalHandTracking(handData, forceSyncUI = false) {
    this.externalHandTracking = handData;
    if (!handData) return;
    for (const s of ['L', 'R']) {
      const hd = handData[s];
      if (!hd) continue;
      const dst = this.targetHandStates[s];
      const cur = this.handStates[s];
      if (hd.fingers) {
        dst.mode = 'rig5';
        cur.mode = 'rig5';
        if (hd.facing) {
          dst.facing = hd.facing;
          cur.facing = hd.facing;
        }
        if (typeof hd.fingers.spread === 'number') dst.spread = hd.fingers.spread;
        for (const fk of FINGER_KEYS) {
          if (typeof hd.fingers[fk] === 'number') {
            dst.curls[fk] = Math.max(0, Math.min(1, hd.fingers[fk]));
          }
        }
      } else if (hd.sign) {
        dst.mode = 'sprite';
        cur.mode = 'sprite';
        dst.spriteSign = hd.sign;
        cur.spriteSign = hd.sign;
      }
    }
    const now = performance.now();
    const handsTabActive = document.getElementById('pane-hands')?.classList.contains('active');
    if (forceSyncUI || (handsTabActive && now - this._lastHandUISyncMs > 120)) {
      this._lastHandUISyncMs = now;
      this._syncHandUI();
    }
  }

  _syncTrackingUI(st) {
    const dot = document.getElementById('track-status-dot');
    const text = document.getElementById('track-status-text');
    const errBox = document.getElementById('track-error-box');
    const camBtn = document.getElementById('btn-cam-toggle');
    const demoBtn = document.getElementById('btn-cam-demo');
    const handBtn = document.getElementById('btn-track-hands');
    const handModeWrap = document.getElementById('track-hand-mode-wrap');

    const active = st.status === 'running' || st.status === 'simulating';

    if (dot) {
      dot.className = `track-dot ${st.status}`;
    }
    if (text) {
      text.textContent = st.statusText || '未启动';
    }
    if (errBox) {
      if (st.errorMessage) {
        errBox.textContent = st.errorMessage;
        errBox.classList.remove('hidden');
      } else {
        errBox.textContent = '';
        errBox.classList.add('hidden');
      }
    }
    if (camBtn) {
      const isCam = st.status === 'running';
      camBtn.classList.toggle('stopping', isCam);
      camBtn.textContent = isCam ? '⏹ 停止摄像头' : st.status === 'loading' ? '⏳ 首次加载较慢，请稍等...' : '📹 开启摄像头面捕';
    }
    if (demoBtn) {
      const isSim = st.status === 'simulating';
      demoBtn.classList.toggle('stopping', isSim);
      demoBtn.textContent = isSim ? '⏹ 停止模拟' : '🧪 模拟体验';
    }
    if (handBtn) {
      handBtn.classList.toggle('on', Boolean(st.handTrackingEnabled));
    }
    if (handModeWrap) {
      handModeWrap.classList.toggle('hidden', !st.handTrackingEnabled);
    }

    // Stage 4.1 / 4.2 Glasses / Wink / Pose 1B / Wide FOV / Closed-Eye Calibration / Camera Picker UI sync
    const glBtn = document.getElementById('btn-track-glasses');
    if (glBtn) glBtn.classList.toggle('on', Boolean(st.glassesMode));

    const lbBtn = document.getElementById('btn-track-linked-blink');
    if (lbBtn) lbBtn.classList.toggle('on', Boolean(st.linkedBlink));

    if (st.winkAssist) {
      document.querySelectorAll('#wink-assist-group .wink-seg-btn').forEach((b) =>
        b.classList.toggle('active', b.dataset.wink === st.winkAssist)
      );
    }

    const poseBtn = document.getElementById('btn-track-pose');
    if (poseBtn) poseBtn.classList.toggle('on', Boolean(st.poseAssistEnabled));
    const poseSub = document.getElementById('track-pose-sub');
    if (poseSub) {
      if (st.poseLoading) {
        poseSub.textContent = '首次加载本地 Pose 模型 (5.5MB) 较慢，请稍等...';
      } else if (!st.poseAssistEnabled) {
        poseSub.textContent = '已关闭 · 仅使用纯手部 21 点模型';
      } else if (active && st.stats?.poseDetected) {
        const srcL = st.stats.handSources?.L;
        const srcR = st.stats.handSources?.R;
        const anyTakeover = srcL === 'pose' || srcR === 'pose';
        poseSub.textContent = anyTakeover
          ? '🦴 骨架实时接管中（防丢帧生效）'
          : '✅ 已融合肩/肘骨架 · 侧手无缝兜底';
      } else {
        poseSub.textContent = '真肘角驱动 · 侧手/丢帧无缝接管';
      }
    }

    const wideBtn = document.getElementById('btn-track-wide');
    if (wideBtn) {
      wideBtn.classList.toggle('on', Boolean(st.wideFOV));
      wideBtn.textContent = st.wideFOV ? '📐 宽屏16:9' : '📐 标清4:3';
    }

    const closeBtn = document.getElementById('btn-track-calib-close');
    if (closeBtn) {
      const isCal = Boolean(st.stats?.closeCalibActive);
      closeBtn.classList.toggle('calibrating', isCal);
      if (isCal) {
        const sec = ((st.stats.closeCalibRemainMs || 0) / 1000).toFixed(1);
        closeBtn.textContent = `😌 闭眼中 ${sec}s`;
      } else {
        closeBtn.textContent = st.stats?.closePeakL ? '✅ 已校闭眼' : '😌 闭眼1秒校准';
      }
    }

    const eyeDbg = document.getElementById('track-eye-debug');
    if (eyeDbg) {
      if (active && st.stats?.faceDetected) {
        const l = (st.stats.rawBlinkL || 0).toFixed(2);
        const r = (st.stats.rawBlinkR || 0).toFixed(2);
        const wk = st.stats.winkSide ? ` 😉${st.stats.winkSide}` : '';
        eyeDbg.textContent = `L:${l} R:${r}${wk}`;
      } else {
        eyeDbg.textContent = 'L:-- R:--';
      }
    }

    const camSel = document.getElementById('select-camera-device');
    if (camSel) {
      const cams = st.cameras || [];
      if (cams.length > 1) {
        if (camSel.options.length !== cams.length) {
          camSel.innerHTML = '';
          for (const c of cams) {
            const opt = document.createElement('option');
            opt.value = c.deviceId;
            opt.textContent = `📷 ${c.label}`;
            camSel.appendChild(opt);
          }
        }
        if (st.selectedDeviceId) camSel.value = st.selectedDeviceId;
        camSel.classList.remove('hidden');
      } else {
        camSel.classList.add('hidden');
      }
    }

    // Upgrade bottom-left dock into glowing neon FACE WIREFRAME monitor when active
    if (this.telemetry.dock) {
      this.telemetry.dock.classList.toggle('tracking-active', active);
    }
    this._syncDockVisibility();
    if (this.telemetry.wireframeWrap) {
      this.telemetry.wireframeWrap.classList.toggle('hidden', !active);
    }
    if (this.telemetry.dockDot) {
      this.telemetry.dockDot.className =
        'dock-dot' +
        (st.status === 'running'
          ? ' live'
          : st.status === 'simulating'
          ? ' sim'
          : st.status === 'error'
          ? ' error'
          : '');
    }
    if (this.telemetry.dockTitle) {
      this.telemetry.dockTitle.textContent = active ? 'FACE WIREFRAME' : 'RIG TELEMETRY';
    }
    if (this.telemetry.dockTag) {
      this.telemetry.dockTag.textContent =
        st.status === 'running'
          ? `LIVE · ${st.delegate}`
          : st.status === 'simulating'
          ? 'SIM · 478PT'
          : '本地离线面捕';
    }
  }

  _sidesFor(side) {
    return side === 'both' ? ['L', 'R'] : [side === 'L' ? 'L' : 'R'];
  }

  setHandMode(side, mode) {
    const m = mode === 'rig5' ? 'rig5' : 'sprite';
    for (const s of this._sidesFor(side)) {
      this.targetHandStates[s].mode = m;
      this.handStates[s].mode = m;
    }
    this._syncHandUI();
  }

  setHandSign(side, signId) {
    for (const s of this._sidesFor(side)) {
      this.targetHandStates[s].spriteSign = signId;
      this.handStates[s].spriteSign = signId;
    }
    this._syncHandUI();
  }

  setHandFacing(side, facing) {
    const f = facing === 'back' ? 'back' : 'palm';
    for (const s of this._sidesFor(side)) {
      this.targetHandStates[s].facing = f;
      this.handStates[s].facing = f;
    }
    this._syncHandUI();
  }

  setFingerState(side, state) {
    if (!state) return;
    for (const s of this._sidesFor(side)) {
      const dst = this.targetHandStates[s];
      if (state.facing) {
        dst.facing = state.facing;
        this.handStates[s].facing = state.facing;
      }
      if (typeof state.spread === 'number') dst.spread = state.spread;
      for (const fk of FINGER_KEYS) {
        if (typeof state[fk] === 'number') {
          dst.curls[fk] = Math.max(0, Math.min(1, state[fk]));
        }
      }
    }
    this._syncHandUI();
  }

  applyFingerPreset(side, presetId) {
    const preset = FINGER_PRESETS.find((p) => p.id === presetId);
    if (!preset) return;
    const obj = { spread: preset.spread };
    FINGER_KEYS.forEach((fk, idx) => {
      obj[fk] = preset.curls[idx];
    });
    this.setFingerState(side, obj);
    for (const [id, btn] of Object.entries(this.fingerPresetBtns)) {
      btn.classList.toggle('active', id === presetId);
    }
  }

  _syncHandUI() {
    const refSide = this.activeHandTarget === 'R' ? 'R' : 'L';
    const st = this.targetHandStates[refSide];

    document.querySelectorAll('#hand-target-group .seg-full-btn').forEach((b) =>
      b.classList.toggle('active', b.dataset.handTarget === this.activeHandTarget)
    );
    document.querySelectorAll('#hand-track-group .track-btn').forEach((b) =>
      b.classList.toggle('active', b.dataset.track === st.mode)
    );
    document.querySelectorAll('#hand-facing-group .facing-btn').forEach((b) =>
      b.classList.toggle('active', b.dataset.facing === st.facing)
    );

    const sprSec = document.getElementById('section-track-sprite');
    const r5Sec = document.getElementById('section-track-rig5');
    if (sprSec && r5Sec) {
      sprSec.classList.toggle('hidden', st.mode !== 'sprite');
      r5Sec.classList.toggle('hidden', st.mode !== 'rig5');
    }

    for (const [sid, btn] of Object.entries(this.handSignBtns)) {
      btn.classList.toggle('active', sid === st.spriteSign);
    }

    for (const fk of FINGER_KEYS) {
      const el = this.fingerSliderEls[fk];
      if (!el) continue;
      const v = st.curls[fk] ?? 0;
      el.input.value = v;
      el.valSpan.textContent = `${Math.round(v * 100)}%`;
    }
    if (this.fingerSliderEls.spread) {
      this.fingerSliderEls.spread.input.value = st.spread ?? 0;
      this.fingerSliderEls.spread.valSpan.textContent = (st.spread ?? 0).toFixed(2);
    }
  }

  setGesture(gestureId, syncHandSigns = true) {
    const g = GESTURES[gestureId];
    if (!g) return;
    this.currentGesture = gestureId;
    this.pinnedHands.L = null;
    this.pinnedHands.R = null;
    document.querySelectorAll('#gesture-grid .gesture-btn').forEach((b) =>
      b.classList.toggle('active', b.dataset.gesture === gestureId)
    );
    // Sync Track-1 hand signs automatically when in sprite mode (never overwrites user's Track-2 5-finger mode!)
    if (syncHandSigns) {
      if (g.handL && this.targetHandStates.L.mode === 'sprite') {
        this.targetHandStates.L.spriteSign = g.handL;
        this.handStates.L.spriteSign = g.handL;
      }
      if (g.handR && this.targetHandStates.R.mode === 'sprite') {
        this.targetHandStates.R.spriteSign = g.handR;
        this.handStates.R.spriteSign = g.handR;
      }
      this._syncHandUI();
    }
    if (this.driverMode === 'manual') {
      const sample = g.eval(this.physics.time);
      Object.assign(this.manualParams, sample);
      this._syncParamSlidersFrom(this.manualParams);
    }
  }

  setExpression(exprId) {
    if (!EXPRESSIONS[exprId]) return;
    this.currentExpr = exprId;
    document.querySelectorAll('#expr-grid .expr-btn').forEach((b) =>
      b.classList.toggle('active', b.dataset.expr === exprId)
    );
    if (exprId === 'happy' || exprId === 'wink') {
      this.physics.triggerEarTwitch('both', 0.9);
      this.physics.triggerTailWag(0.8);
    } else if (exprId === 'surprised') {
      this.physics.triggerEarTwitch('both', 1.3);
    }
    // Auto-link matching hand gesture if enabled!
    const linked = EXPRESSIONS[exprId].linkedGesture;
    if (this.settings.exprLinkGesture && linked && GESTURES[linked]) {
      this.setGesture(linked);
    }
    if (this.driverMode === 'manual') {
      Object.assign(this.manualParams, EXPRESSIONS[exprId].overrides);
      this._syncParamSlidersFrom(this.manualParams);
    }
  }

  _syncParamSlidersFrom(src) {
    for (const [key, { input, valSpan, def }] of Object.entries(this.paramSliderEls)) {
      const v = src[key] ?? 0;
      input.value = v;
      valSpan.textContent = `${v.toFixed(def.step >= 0.5 ? 1 : 2)}${def.unit || ''}`;
    }
  }

  _computeTargetParams(t) {
    const expr = EXPRESSIONS[this.currentExpr] || EXPRESSIONS.neutral;
    const ov = expr.overrides;

    if (this.driverMode === 'manual') {
      const res = { ...this.manualParams };
      if (this.activeDragIK.L) this._applyArmSolTo(res, 'L', this.activeDragIK.L);
      if (this.activeDragIK.R) this._applyArmSolTo(res, 'R', this.activeDragIK.R);
      return res;
    }

    let angleX = 0;
    let angleY = 0;
    let angleZ = ov.headTiltBias || 0;
    let bodyAngleX = 0;
    let bodyAngleZ = 0;
    let eyeBallX = 0;
    let eyeBallY = 0;

    if (this.driverMode === 'tracking' && this.externalTracking) {
      const tracked = { ...DEFAULT_PARAMS, ...ov, ...this.externalTracking };
      this._applyHandSources(tracked, t);
      return tracked;
    }

    if (this.driverMode === 'mouse') {
      // When dragging a hand, gently look toward the dragged hand!
      let mx = this.mouseNorm.inside ? this.mouseNorm.x : Math.sin(t * 0.55) * 0.14;
      let my = this.mouseNorm.inside ? this.mouseNorm.y : Math.cos(t * 0.42) * 0.08;
      if (this.dragHand) {
        mx *= 0.65;
        my *= 0.65;
      }
      angleX = mx * 24;
      angleY = -my * 18;
      angleZ = (ov.headTiltBias || 0) - mx * 7.5;
      bodyAngleX = mx * 8.5;
      bodyAngleZ = mx * 3.8;
      eyeBallX = Math.max(-1, Math.min(1, mx * 1.15));
      eyeBallY = Math.max(-1, Math.min(1, -my * 1.05));
    } else if (this.driverMode === 'auto') {
      angleX = Math.sin(t * 0.85) * 19 + Math.sin(t * 1.7) * 4;
      angleY = Math.sin(t * 0.62 + 0.8) * 12;
      angleZ = (ov.headTiltBias || 0) + Math.sin(t * 0.95 - 0.5) * 10;
      bodyAngleX = Math.sin(t * 0.85 - 0.35) * 8;
      bodyAngleZ = Math.sin(t * 0.85 - 0.55) * 4.5;
      eyeBallX = Math.sin(t * 0.85 + 0.25) * 0.72;
      eyeBallY = Math.sin(t * 0.62 + 1.0) * 0.45;
    }

    const pet = this.physics.petGlow;
    const eyeOpenL = lerp(ov.eyeOpenL, 0.0, Math.min(1, pet * 1.35));
    const eyeOpenR = lerp(ov.eyeOpenR, 0.0, Math.min(1, pet * 1.35));
    const eyeSmile = Math.min(1, ov.eyeSmile + pet * 0.95);
    const mouthOpen = Math.max(ov.mouthOpen, pet * 0.72);
    const mouthForm = Math.max(ov.mouthForm, pet * 0.85);
    const earMood = Math.min(1, ov.earMood + pet * 0.45);

    const out = {
      ...DEFAULT_PARAMS,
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
      browLY: ov.browLY,
      browRY: ov.browRY,
      browAngle: ov.browAngle,
      mouthOpen,
      mouthForm,
      cheekBlush: expr === EXPRESSIONS.happy ? 0.55 : 0.0,
      earMood,
      breath: this.params.breath,
    };

    this._applyHandSources(out, t);
    return out;
  }

  _applyHandSources(out, t) {
    // 1. Base animated gesture (in Auto mode, smoothly cycle showcase gestures + matching hand signs every ~4.5s)
    let activeGestId = this.currentGesture;
    if (this.driverMode === 'auto' && !this.pinnedHands.L && !this.pinnedHands.R) {
      const idx = Math.floor(t / 4.5) % AUTO_GESTURE_CYCLE.length;
      activeGestId = AUTO_GESTURE_CYCLE[idx];
      const ag = GESTURES[activeGestId];
      if (ag) {
        if (ag.handL && this.handStates.L.mode === 'sprite') this.handStates.L.spriteSign = ag.handL;
        if (ag.handR && this.handStates.R.mode === 'sprite') this.handStates.R.spriteSign = ag.handR;
      }
    }
    const g = GESTURES[activeGestId] || GESTURES.idle;
    const armPose = g.eval(t);
    Object.assign(out, armPose);

    // 2. Stage 4 / 4.2 External Hand + Option 1B Pose Tracking override
    if (this.externalHandTracking) {
      for (const side of ['L', 'R']) {
        const hd = this.externalHandTracking[side];
        if (!hd) continue;
        if (typeof hd.x === 'number' && typeof hd.y === 'number') {
          this._applyArmSolTo(out, side, this.rig.solveArmIK(side, hd.x, hd.y, hd.poseHint || null));
        } else {
          this._applyArmSolTo(out, side, hd);
        }
      }
    }

    // 3. Pinned hands override
    if (this.pinnedHands.L) this._applyArmSolTo(out, 'L', this.pinnedHands.L);
    if (this.pinnedHands.R) this._applyArmSolTo(out, 'R', this.pinnedHands.R);

    // 4. Active live pointer IK drag (highest priority!)
    if (this.activeDragIK.L) this._applyArmSolTo(out, 'L', this.activeDragIK.L);
    if (this.activeDragIK.R) this._applyArmSolTo(out, 'R', this.activeDragIK.R);
  }

  _updateTelemetryHUD(phys) {
    const yawPct = ((this.params.angleX + 30) / 60) * 100;
    const pitchPct = ((this.params.angleY + 30) / 60) * 100;
    const eyeOpenAvg =
      ((this.params.eyeOpenL + this.params.eyeOpenR) * 0.5) * phys.blinkFactor;
    const eyePct = Math.min(100, Math.max(0, eyeOpenAvg * 100));
    const mouthPct = Math.min(100, Math.max(0, this.params.mouthOpen * 100));

    this.telemetry.barYaw.style.width = `${yawPct.toFixed(1)}%`;
    this.telemetry.valYaw.textContent = `${this.params.angleX.toFixed(0)}°`;

    this.telemetry.barPitch.style.width = `${pitchPct.toFixed(1)}%`;
    this.telemetry.valPitch.textContent = `${this.params.angleY.toFixed(0)}°`;

    this.telemetry.barEye.style.width = `${eyePct.toFixed(1)}%`;
    this.telemetry.valEye.textContent = eyeOpenAvg.toFixed(2);

    this.telemetry.barMouth.style.width = `${mouthPct.toFixed(1)}%`;
    this.telemetry.valMouth.textContent = this.params.mouthOpen.toFixed(2);
  }

  _tick(now) {
    const dt = Math.min(0.05, (now - this.lastFrameTime) / 1000);
    this.lastFrameTime = now;

    this.fpsAccum += dt;
    this.fpsFrames++;
    if (this.fpsAccum >= 0.35) {
      const fps = Math.round(this.fpsFrames / this.fpsAccum);
      this.telemetry.fpsBadge.textContent = `${fps} FPS`;
      this.fpsAccum = 0;
      this.fpsFrames = 0;
    }

    if (this.cameraAnimating) {
      const k = 1 - Math.exp(-dt * 9.5);
      this.camera.focusX = lerp(this.camera.focusX, this.targetCamera.focusX, k);
      this.camera.focusY = lerp(this.camera.focusY, this.targetCamera.focusY, k);
      this.camera.zoom = lerp(this.camera.zoom, this.targetCamera.zoom, k);
      if (
        Math.abs(this.camera.focusX - this.targetCamera.focusX) < 0.25 &&
        Math.abs(this.camera.focusY - this.targetCamera.focusY) < 0.25 &&
        Math.abs(this.camera.zoom - this.targetCamera.zoom) < 0.002
      ) {
        Object.assign(this.camera, this.targetCamera);
        this.cameraAnimating = false;
      }
    }

    const target = this._computeTargetParams(this.physics.time);
    const isLiveTracking = this.driverMode === 'tracking' && Boolean(this.externalTracking);
    // In tracking mode, 1€ Filter inside tracker.js already provides optimal speed-adaptive smoothing,
    // so use a crisp catch-up rate here to avoid double-smoothing latency.
    const smoothRate = isLiveTracking ? 24 : this.driverMode === 'manual' ? 18 : 10.5;
    const armRate = this.dragHand ? 22 : isLiveTracking ? 20 : 9.2;
    const pLerp = 1 - Math.exp(-dt * smoothRate);
    const armLerp = 1 - Math.exp(-dt * armRate);
    for (const key of Object.keys(this.params)) {
      const rate = key.startsWith('arm') ? armLerp : pLerp;
      this.params[key] = lerp(this.params[key], target[key], rate);
    }

    // Smoothly interpolate Track 2 independent 5-finger curls & spread for silky 60fps finger flexing!
    const fingerLerp = 1 - Math.exp(-dt * (isLiveTracking ? 22.0 : 14.0));
    for (const s of ['L', 'R']) {
      const cur = this.handStates[s];
      const tgt = this.targetHandStates[s];
      cur.spread = lerp(cur.spread, tgt.spread, fingerLerp);
      for (const fk of FINGER_KEYS) {
        cur.curls[fk] = lerp(cur.curls[fk], tgt.curls[fk], fingerLerp);
      }
    }

    const exprConfig = EXPRESSIONS[this.currentExpr] || EXPRESSIONS.neutral;
    // Pause autoBlink while live face tracking drives real user blinks (keeps hair/ears/tail/cloth physics alive!)
    const effSettings = isLiveTracking ? { ...this.settings, autoBlink: false } : this.settings;
    const phys = this.physics.update(dt, this.params, effSettings, exprConfig);
    this.rig.evaluate(this.params, phys, effSettings, this.handStates);

    this.particles.updateAndRender(
      dt,
      this.settings.starParticles,
      this.renderer,
      this.camera,
      this.params.angleX / 30,
      this.params.angleY / 30
    );

    // Draw interactive star-ring hand drag handles if hovered/dragged/pinned
    this.particles.drawHandHandles(this.renderer, this.camera, this.rig.joints, {
      hoverHand: this.hoverHand,
      dragHand: this.dragHand,
      pinnedHands: this.pinnedHands,
    });

    this.renderer.render(this.camera, {
      showWireframe: this.viewMode === 'mesh' || this.viewMode === 'wireframe',
      wireframeOnly: this.viewMode === 'wireframe',
      wireframeOpacity: this.viewMode === 'wireframe' ? 1.0 : 0.72,
      highlightLayerId: this.highlightLayerId,
      boneLines: this.rig.boneLines,
    });

    this._updateTelemetryHUD(phys);

    requestAnimationFrame((t) => this._tick(t));
  }
}

window.addEventListener('DOMContentLoaded', () => {
  const app = new HakimiStudioApp();
  window.__hakimiApp = app;
  app.init();
});
