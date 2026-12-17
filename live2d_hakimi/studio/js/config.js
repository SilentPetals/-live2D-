/**
 * Hakimi Live2D Studio — Configuration (v3: Seamless Shoulders + Dual-Track Hands)
 *
 * All coordinates are in master illustration space: 1152 x 1536.
 */

export const CANVAS_W = 1152;
export const CANVAS_H = 1536;
export const CENTER_X = 576;

export const LANDMARKS = {
  groundY: 1496,
  ankleL: { x: 505, y: 1458 },
  ankleR: { x: 647, y: 1458 },
  kneeY: 1090,
  hipL: { x: 515, y: 790 },
  hipR: { x: 637, y: 790 },
  pelvis: { x: 576, y: 740 },
  waist: { x: 576, y: 585 },
  chest: { x: 576, y: 455 },

  // Articulated 3-segment arm pivots (centered on bare-shoulder Bezier tube midline)
  shoulderL: { x: 485, y: 380 },
  elbowL:    { x: 444, y: 520 },
  wristL:    { x: 346, y: 712 },
  handL:     { x: 322, y: 748 },

  shoulderR: { x: 667, y: 380 },
  elbowR:    { x: 708, y: 520 },
  wristR:    { x: 806, y: 712 },
  handR:     { x: 830, y: 748 },

  neck: { x: 576, y: 318 },
  headCenter: { x: 576, y: 226 },
  faceCenter: { x: 576, y: 234 },
  eyeL: { x: 536, y: 246, irisX: 539, irisY: 245.5 },
  eyeR: { x: 617, y: 246, irisX: 613.5, irisY: 245.5 },
  browL: { x: 538, y: 209 },
  browR: { x: 613, y: 209 },
  mouth: { x: 576, y: 286, openAnchorY: 283 },
  earLBase: { x: 508, y: 148 },
  earRBase: { x: 644, y: 148 },
  ahogeRoot: { x: 574, y: 122 },
  sideHairLRoot: { x: 506, y: 274 },
  sideHairRRoot: { x: 646, y: 274 },
  tailRoot: { x: 590, y: 728 },
  coatLRoot: { x: 486, y: 654 },
  coatRRoot: { x: 666, y: 654 },
  starCharmPivot: { x: 675, y: 232 },
};

/**
 * Wireframe overlay palette per semantic category (RGBA 0..1)
 */
export const CATEGORY_COLORS = {
  hair: [0.35, 0.88, 1.0, 0.72],
  ears: [0.96, 0.45, 0.92, 0.78],
  face: [1.0, 0.78, 0.58, 0.72],
  eyes: [1.0, 0.36, 0.62, 0.88],
  mouth: [1.0, 0.52, 0.45, 0.88],
  body: [0.55, 0.66, 1.0, 0.68],
  outfit: [0.68, 0.56, 1.0, 0.74],
  arm: [0.42, 0.94, 0.76, 0.80],
  tail: [0.95, 0.48, 0.84, 0.78],
  accessory: [1.0, 0.9, 0.45, 0.85],
};

/**
 * Exact Back-to-Front Z-Order of all 34 extracted RGBA PNG layers.
 * Key Live2D layering craft:
 * - Upper arms (09a/10a) render BEHIND 07_torso's rounded shoulders so raising arms +120 deg
 *   never clips over the collarbone/halter straps.
 * - Hands (09c/10c) render directly BEHIND their forearm bell sleeves (09b/10b) so wrists
 *   emerge organically from inside the ruffled cuffs, AND both sit in front of torso/hair
 *   so waving/cheek-touch poses pass cleanly in front of chest & hair!
 */
export const LAYER_SPECS = [
  { id: '01_tail',          label: '猫尾',           category: 'tail',      cols: 8,  rows: 14, pad: 12 },
  { id: '02_hair_back',     label: '后长发',         category: 'hair',      cols: 12, rows: 16, pad: 14 },
  { id: '03_coat_tail_L',   label: '左星空燕尾',     category: 'outfit',    cols: 8,  rows: 14, pad: 10 },
  { id: '04_coat_tail_R',   label: '右星空燕尾',     category: 'outfit',    cols: 8,  rows: 14, pad: 10 },
  { id: '05_leg_L',         label: '左腿',           category: 'body',      cols: 6,  rows: 12, pad: 8 },
  { id: '06_leg_R',         label: '右腿',           category: 'body',      cols: 6,  rows: 12, pad: 8 },

  // Continuous clavicle-to-upper-arm meshes (16x18 dense grid for silky Cubic Bezier tube skinning!)
  { id: '09a_upper_arm_L',  label: '左大臂/上袖',    category: 'arm',       cols: 16, rows: 18, pad: 8 },
  { id: '10a_upper_arm_R',  label: '右大臂/上袖',    category: 'arm',       cols: 16, rows: 18, pad: 8 },

  { id: '07_torso',         label: '躯干/上衣',      category: 'body',      cols: 8,  rows: 10, pad: 8 },
  { id: '08_skirt',         label: '星空短裙',       category: 'outfit',    cols: 10, rows: 8,  pad: 10 },

  // Head & hair stack
  { id: '11_ear_L',         label: '左猫耳/丸子',    category: 'ears',      cols: 8,  rows: 8,  pad: 8 },
  { id: '12_ear_R',         label: '右猫耳/丸子',    category: 'ears',      cols: 8,  rows: 8,  pad: 8 },
  { id: '13_ahoge',         label: '呆毛',           category: 'hair',      cols: 5,  rows: 8,  pad: 6 },
  { id: '24_hair_side_L',   label: '左鬓角长发',     category: 'hair',      cols: 6,  rows: 12, pad: 8 },
  { id: '25_hair_side_R',   label: '右鬓角长发',     category: 'hair',      cols: 6,  rows: 12, pad: 8 },
  { id: '14_face_base',     label: '面部底图',       category: 'face',      cols: 10, rows: 10, pad: 8 },

  // Left eye stack (stencil ref 1)
  { id: '15_eye_L_white',   label: '左眼白',         category: 'eyes',      cols: 6,  rows: 6,  pad: 6, stencilWrite: 1 },
  { id: '16_eye_L_iris',    label: '左异色瞳(粉)',   category: 'eyes',      cols: 5,  rows: 5,  pad: 6, stencilTest: 1, maskSource: '15_eye_L_white' },
  { id: '17_eye_L_lash',    label: '左睫毛',         category: 'eyes',      cols: 6,  rows: 6,  pad: 6 },
  { id: '17b_eye_L_closed', label: '左闭眼笑弧',     category: 'eyes',      cols: 6,  rows: 4,  pad: 6 },

  // Right eye stack (stencil ref 2)
  { id: '18_eye_R_white',   label: '右眼白',         category: 'eyes',      cols: 6,  rows: 6,  pad: 6, stencilWrite: 2 },
  { id: '19_eye_R_iris',    label: '右异色瞳(金)',   category: 'eyes',      cols: 5,  rows: 5,  pad: 6, stencilTest: 2, maskSource: '18_eye_R_white' },
  { id: '20_eye_R_lash',    label: '右睫毛',         category: 'eyes',      cols: 6,  rows: 6,  pad: 6 },
  { id: '20b_eye_R_closed', label: '右闭眼笑弧',     category: 'eyes',      cols: 6,  rows: 4,  pad: 6 },

  // Mouths
  { id: '23_mouth_neutral', label: '微笑嘴',         category: 'mouth',     cols: 6,  rows: 4,  pad: 6 },
  { id: '23b_mouth_open',   label: '双虎牙张嘴',     category: 'mouth',     cols: 6,  rows: 6,  pad: 6 },

  // Foreground hair & accessories
  { id: '26_hair_bangs',    label: '前刘海',         category: 'hair',      cols: 10, rows: 8,  pad: 8 },
  { id: '21_eyebrow_L',     label: '左眉毛',         category: 'eyes',      cols: 5,  rows: 3,  pad: 4 },
  { id: '22_eyebrow_R',     label: '右眉毛',         category: 'eyes',      cols: 5,  rows: 3,  pad: 4 },
  { id: '27_star_clip',     label: '星形发饰/吊坠',  category: 'accessory', cols: 6,  rows: 10, pad: 8 },

  // Articulated foreground forearms & hands (hands emerge from inside ruffled bell cuffs)
  { id: '09c_hand_L',       label: '左手掌',         category: 'arm',       cols: 7,  rows: 7,  pad: 6, handSlot: 'L' },
  { id: '09b_forearm_L',    label: '左小臂/星空广袖', category: 'arm',      cols: 10, rows: 14, pad: 10 },
  { id: '10c_hand_R',       label: '右手掌',         category: 'arm',       cols: 7,  rows: 7,  pad: 6, handSlot: 'R' },
  { id: '10b_forearm_R',    label: '右小臂/星空广袖', category: 'arm',      cols: 10, rows: 14, pad: 10 },
];

/**
 * Track 1: Hand-Drawn Sprite Signs (10 poses: original relaxed + 9 Nano Banana 3x3 sprites)
 */
export const HAND_SPRITE_SIGNS = [
  { id: 'relaxed',  label: '原版放松', icon: '🕊️' },
  { id: 'open',     label: '五指张开', icon: '🖐️' },
  { id: 'peace',    label: '剪刀比耶', icon: '✌️' },
  { id: 'point',    label: '食指点脸', icon: '☝️' },
  { id: 'catpaw',   label: '猫爪萌拳', icon: '🐾' },
  { id: 'fist',     label: '可爱握拳', icon: '✊' },
  { id: 'thumbsup', label: '竖指点赞', icon: '👍' },
  { id: 'ok',       label: 'OK 手势',  icon: '👌' },
  { id: 'three',    label: '竖起三指', icon: '3️⃣' },
  { id: 'heart',    label: '单手比心', icon: '🫰' },
];

/**
 * Track 2: Independent 5-Finger Rig (Dual-Side: Palm-Front & Back-of-Hand)
 * Each finger value is curl in [0 = extended straight .. 1 = curled into palm].
 */
export const FINGER_KEYS = ['thumb', 'index', 'middle', 'ring', 'pinky'];
export const FINGER_LABELS = {
  thumb:  '大拇指',
  index:  '食指',
  middle: '中指',
  ring:   '无名指',
  pinky:  '小拇指',
};

export const FINGER_PRESETS = [
  { id: 'f0',     label: '握拳 0',   icon: '✊', curls: [0.95, 1.0,  1.0,  1.0,  1.0],  spread: -0.35 },
  { id: 'f1',     label: '比 1',     icon: '☝️', curls: [0.90, 0.0,  1.0,  1.0,  1.0],  spread: 0.0 },
  { id: 'f2',     label: '比耶 2',   icon: '✌️', curls: [0.92, 0.0,  0.0,  1.0,  1.0],  spread: 0.35 },
  { id: 'f3',     label: '比 3',     icon: '3️⃣', curls: [0.92, 0.0,  0.0,  0.0,  1.0],  spread: 0.25 },
  { id: 'f4',     label: '比 4',     icon: '4️⃣', curls: [0.95, 0.0,  0.0,  0.0,  0.0],  spread: 0.20 },
  { id: 'f5',     label: '张开 5',   icon: '🖐️', curls: [0.0,  0.0,  0.0,  0.0,  0.0],  spread: 0.30 },
  { id: 'rock',   label: '摇滚',     icon: '🤘', curls: [0.85, 0.0,  1.0,  1.0,  0.0],  spread: 0.45 },
  { id: 'callme', label: '666',      icon: '🤙', curls: [0.0,  1.0,  1.0,  1.0,  0.0],  spread: 0.40 },
  { id: 'ily',    label: '爱你',     icon: '🤟', curls: [0.0,  0.0,  1.0,  1.0,  0.0],  spread: 0.45 },
  { id: 'thumb1', label: '点赞',     icon: '👍', curls: [0.0,  1.0,  1.0,  1.0,  1.0],  spread: 0.20 },
];

export function createDefaultHandState() {
  return {
    mode: 'sprite',          // 'sprite' (Track 1) | 'rig5' (Track 2)
    spriteSign: 'relaxed',   // one of HAND_SPRITE_SIGNS ids
    facing: 'palm',          // 'palm' (掌心朝前) | 'back' (手背朝前)
    spread: 0.0,             // -0.6 .. +1.0 finger fan splay
    curls: {
      thumb: 0.0,
      index: 0.0,
      middle: 0.0,
      ring: 0.0,
      pinky: 0.0,
    },
  };
}

export const CAMERA_PRESETS = {
  half: {
    name: '半身',
    focusX: 576,
    focusY: 470,
    zoom: 1.56,
  },
  full: {
    name: '全身',
    focusX: 576,
    focusY: 778,
    zoom: 0.94,
  },
  face: {
    name: '面部特写',
    focusX: 576,
    focusY: 235,
    zoom: 3.15,
  },
};

export const DEFAULT_PHYSICS = {
  waistAmp: 1.0,           // 腰部摆动幅度
  waistSpeed: 1.0,         // 腰部摆动速度
  hairPhysics: 1.0,        // 头发物理柔顺度
  tailWag: 1.0,            // 猫尾摆动幅度
  earBounce: 1.0,          // 猫耳/呆毛弹性
  outfitPhysics: 1.0,      // 燕尾/广袖/裙摆物理
  starParticles: true,     // 星光粒子特效
  autoBlink: true,         // 自动眨眼
  autoBreath: true,        // 自动呼吸
  autoEarTwitch: true,     // 偶尔抖猫耳
  exprLinkGesture: true,   // 表情自动联动手势
  pinHandPose: false,      // 拖拽松手后锁定手部姿势
};

export const DEFAULT_PARAMS = {
  angleX: 0,         // -30 .. +30 deg (head yaw)
  angleY: 0,         // -30 .. +30 deg (head pitch)
  angleZ: 0,         // -30 .. +30 deg (head roll)
  bodyAngleX: 0,     // -15 .. +15 deg (torso turn / hip shift)
  bodyAngleZ: 0,     // -12 .. +12 deg (waist tilt)
  eyeOpenL: 1.0,     // 0 .. 1.15
  eyeOpenR: 1.0,     // 0 .. 1.15
  eyeSmile: 0.0,     // 0 .. 1
  eyeBallX: 0.0,     // -1 .. +1
  eyeBallY: 0.0,     // -1 .. +1
  browLY: 0.0,       // -1 .. +1
  browRY: 0.0,       // -1 .. +1
  browAngle: 0.0,    // -1 (angry) .. +1 (happy/worried)
  mouthOpen: 0.0,    // 0 .. 1
  mouthForm: 0.0,    // -1 (pout) .. +1 (wide smile)
  cheekBlush: 0.0,   // 0 .. 1
  earMood: 0.0,      // -1 (flattened) .. +1 (perked up)
  breath: 0.0,       // 0 .. 1

  // Articulated 3-segment arm parameters (symmetric: + = raise outward/upward)
  armLShoulder: 0.0, // -25 .. +120 deg
  armLElbow: 0.0,    // -90 .. +115 deg
  armLWrist: 0.0,    // -45 .. +45 deg
  armRShoulder: 0.0, // -25 .. +120 deg
  armRElbow: 0.0,    // -90 .. +115 deg
  armRWrist: 0.0,    // -45 .. +45 deg
};

/**
 * Built-in Gesture Presets with live organic sinusoidal choreography!
 * Positive angles are always symmetric (raising outward & bending upward).
 */
export const GESTURES = {
  idle: {
    name: '自然垂手',
    icon: '🕊️',
    handL: 'relaxed',
    handR: 'relaxed',
    eval(t) {
      // Gentle breathing float + occasional soft playful wrist sway
      const breathWave = Math.sin(t * 1.65 - Math.PI * 0.5);
      const gentleLift = Math.max(0, Math.sin(t * 0.42 - 0.8)) * 10;
      return {
        armLShoulder: 2 + breathWave * 2.5 + gentleLift * 0.5,
        armLElbow: 4 + Math.sin(t * 1.1) * 3.5 + gentleLift * 0.9,
        armLWrist: Math.sin(t * 1.4) * 5,
        armRShoulder: 2 + breathWave * 2.5,
        armRElbow: 4 + Math.cos(t * 1.05) * 3.5,
        armRWrist: Math.cos(t * 1.35) * 5,
      };
    },
  },
  wave: {
    name: '挥手打招呼',
    icon: '👋',
    handL: 'relaxed',
    handR: 'open',
    eval(t) {
      // Viewer's right arm raised cheerily waving, left arm soft counter-balance
      const wave = Math.sin(t * 6.8);
      const waveLag = Math.sin(t * 6.8 - 0.65);
      return {
        armLShoulder: 10 + Math.sin(t * 2.1) * 3,
        armLElbow: 18 + Math.sin(t * 2.1 + 0.5) * 4,
        armLWrist: 8 + Math.sin(t * 2.1) * 5,
        armRShoulder: 62 + Math.sin(t * 3.4) * 4,
        armRElbow: 56 + wave * 15,
        armRWrist: 10 + waveLag * 24,
      };
    },
  },
  cheer: {
    name: '双手欢呼',
    icon: '🙌',
    handL: 'peace',
    handR: 'peace',
    eval(t) {
      const bounce = Math.sin(t * 5.2);
      const lag = Math.sin(t * 5.2 - 0.55);
      return {
        armLShoulder: 86 + bounce * 8,
        armLElbow: 24 + lag * 11,
        armLWrist: 12 + lag * 16,
        armRShoulder: 86 - bounce * 8,
        armRElbow: 24 - lag * 11,
        armRWrist: 12 - lag * 16,
      };
    },
  },
  cheek: {
    name: '贴脸可爱',
    icon: '🌸',
    handL: 'point',
    handR: 'heart',
    eval(t) {
      // Viewer's left hand tucked affectionately right beside her cheek with index poke!
      const sway = Math.sin(t * 2.2);
      return {
        armLShoulder: 10 + sway * 2.2,
        armLElbow: 138 + sway * 3.0,
        armLWrist: -18 + Math.sin(t * 2.2 - 0.5) * 4,
        armRShoulder: 20 + Math.cos(t * 1.6) * 3,
        armRElbow: 88 + Math.cos(t * 1.6) * 4,
        armRWrist: -10 + Math.cos(t * 1.6) * 4,
      };
    },
  },
  hips: {
    name: '优雅叉腰',
    icon: '✨',
    handL: 'fist',
    handR: 'fist',
    eval(t) {
      // Sassy cat-idol hands-on-hips pose
      const s = Math.sin(t * 2.0);
      return {
        armLShoulder: 36 + s * 2.2,
        armLElbow: -80 - s * 2.5,
        armLWrist: 24,
        armRShoulder: 36 - s * 2.2,
        armRElbow: -80 + s * 2.5,
        armRWrist: 24,
      };
    },
  },
  shy: {
    name: '猫爪护胸',
    icon: '🐾',
    handL: 'catpaw',
    handR: 'catpaw',
    eval(t) {
      // Both forearms lifted softly in front of upper chest with cute neko paws!
      const f = Math.sin(t * 3.2);
      return {
        armLShoulder: 14 + f * 3,
        armLElbow: 96 + f * 4.5,
        armLWrist: -18 + Math.sin(t * 3.2 - 0.4) * 7,
        armRShoulder: 14 - f * 3,
        armRElbow: 96 - f * 4.5,
        armRWrist: -18 - Math.sin(t * 3.2 - 0.4) * 7,
      };
    },
  },
};

export const EXPRESSIONS = {
  neutral: {
    name: '默认待机',
    icon: '✦',
    linkedGesture: 'idle',
    overrides: {
      eyeOpenL: 1.0,
      eyeOpenR: 1.0,
      eyeSmile: 0.0,
      browLY: 0.0,
      browRY: 0.0,
      browAngle: 0.0,
      mouthOpen: 0.0,
      mouthForm: 0.1,
      earMood: 0.0,
      headTiltBias: 0,
    },
    autoBlink: true,
    tailBoost: 1.0,
  },
  happy: {
    name: '虎牙开心笑',
    icon: '✧',
    linkedGesture: 'wave',
    overrides: {
      eyeOpenL: 0.0,
      eyeOpenR: 0.0,
      eyeSmile: 1.0,
      browLY: 0.45,
      browRY: 0.45,
      browAngle: 0.35,
      mouthOpen: 0.92,
      mouthForm: 0.85,
      earMood: 0.65,
      headTiltBias: 5,
    },
    autoBlink: false,
    tailBoost: 2.1,
  },
  wink: {
    name: 'Wink 眨眼',
    icon: '★',
    linkedGesture: 'cheek',
    overrides: {
      eyeOpenL: 0.0,
      eyeOpenR: 1.04,
      eyeSmile: 0.85,
      browLY: 0.35,
      browRY: 0.25,
      browAngle: 0.25,
      mouthOpen: 0.62,
      mouthForm: 0.7,
      earMood: 0.4,
      headTiltBias: -9,
    },
    autoBlink: false,
    tailBoost: 1.5,
  },
  pout: {
    name: '微怒鼓嘴',
    icon: '💢',
    linkedGesture: 'hips',
    overrides: {
      eyeOpenL: 0.74,
      eyeOpenR: 0.74,
      eyeSmile: 0.0,
      browLY: -0.65,
      browRY: -0.65,
      browAngle: -0.95,
      mouthOpen: 0.0,
      mouthForm: -0.85,
      earMood: -0.88,
      headTiltBias: 4,
    },
    autoBlink: true,
    tailBoost: 0.65,
  },
  surprised: {
    name: '惊讶呆萌',
    icon: '❗',
    linkedGesture: 'shy',
    overrides: {
      eyeOpenL: 1.14,
      eyeOpenR: 1.14,
      eyeSmile: 0.0,
      browLY: 0.9,
      browRY: 0.9,
      browAngle: 0.45,
      mouthOpen: 0.52,
      mouthForm: -0.45,
      earMood: 0.95,
      headTiltBias: 0,
    },
    autoBlink: true,
    tailBoost: 0.45,
  },
  sleepy: {
    name: '惬意闭目',
    icon: '☾',
    linkedGesture: 'idle',
    overrides: {
      eyeOpenL: 0.0,
      eyeOpenR: 0.0,
      eyeSmile: 0.55,
      browLY: -0.1,
      browRY: -0.1,
      browAngle: 0.2,
      mouthOpen: 0.0,
      mouthForm: 0.35,
      earMood: -0.35,
      headTiltBias: -5,
    },
    autoBlink: false,
    tailBoost: 0.7,
  },
};
