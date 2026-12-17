/**
 * Hakimi Live2D Studio — Dynamic Starlight Particle System
 *
 * Renders the pastel 4-pointed stars & cosmic dust inspired by Hakimi's
 * character sheet (blue / lavender / sakura-pink / pale gold), synchronized
 * with the Live2D camera parallax.
 */

const PALETTE = [
  { core: '#ffffff', mid: '#8cb8ff', glow: 'rgba(130, 175, 255, 0.55)' },
  { core: '#ffffff', mid: '#d89eff', glow: 'rgba(216, 158, 255, 0.55)' },
  { core: '#fff5fb', mid: '#ff9fe0', glow: 'rgba(255, 159, 224, 0.5)' },
  { core: '#fffdf2', mid: '#ffe08a', glow: 'rgba(255, 224, 138, 0.45)' },
];

export class StarlightParticles {
  constructor(bgCanvas, fgCanvas) {
    this.bgCanvas = bgCanvas;
    this.fgCanvas = fgCanvas;
    this.bgCtx = bgCanvas.getContext('2d');
    this.fgCtx = fgCanvas.getContext('2d');

    this.bgStars = [];
    this.fgSparkles = [];
    this.burstParticles = [];
    this.time = 0;

    this._initParticles();
    this.resize();
  }

  _initParticles() {
    // Signature floating 4-pointed stars in master canvas coordinates
    const anchors = [
      { x: 205, y: 270, size: 32, pal: 0, speed: 0.9, depth: 0.75 },
      { x: 945, y: 315, size: 38, pal: 1, speed: 0.78, depth: 0.85 },
      { x: 165, y: 690, size: 22, pal: 2, speed: 1.15, depth: 0.65 },
      { x: 985, y: 640, size: 25, pal: 0, speed: 1.02, depth: 0.7 },
      { x: 235, y: 1090, size: 30, pal: 1, speed: 0.85, depth: 0.8 },
      { x: 935, y: 1030, size: 28, pal: 3, speed: 0.95, depth: 0.75 },
      { x: 310, y: 145, size: 18, pal: 3, speed: 1.25, depth: 0.6 },
      { x: 845, y: 135, size: 20, pal: 2, speed: 1.1, depth: 0.65 },
      { x: 140, y: 470, size: 15, pal: 1, speed: 1.35, depth: 0.55 },
      { x: 1010, y: 845, size: 19, pal: 2, speed: 1.2, depth: 0.6 },
    ];
    for (let i = 0; i < anchors.length; i++) {
      const a = anchors[i];
      this.bgStars.push({
        baseX: a.x,
        baseY: a.y,
        size: a.size,
        palette: PALETTE[a.pal],
        phase: i * 1.37,
        speed: a.speed,
        depth: a.depth,
      });
    }

    // Drifting ambient dust sparkles
    for (let i = 0; i < 32; i++) {
      this.fgSparkles.push({
        x: 120 + Math.random() * 912,
        y: 60 + Math.random() * 1400,
        vy: -10 - Math.random() * 18,
        vx: (Math.random() - 0.5) * 9,
        size: 3.5 + Math.random() * 8.5,
        phase: Math.random() * Math.PI * 2,
        palette: PALETTE[i % PALETTE.length],
        isDiamond: i % 3 === 0,
      });
    }
  }

  resize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    for (const c of [this.bgCanvas, this.fgCanvas]) {
      const rect = c.getBoundingClientRect();
      const w = Math.max(1, Math.round(rect.width * dpr));
      const h = Math.max(1, Math.round(rect.height * dpr));
      if (c.width !== w || c.height !== h) {
        c.width = w;
        c.height = h;
      }
    }
    this.dpr = dpr;
  }

  /**
   * Spawn a burst of cute stars in master coordinates (e.g., when petting or clicking)
   */
  spawnBurst(mx, my, count = 10) {
    for (let i = 0; i < count; i++) {
      const ang = (Math.PI * 2 * i) / count + (Math.random() - 0.5) * 0.4;
      const spd = 45 + Math.random() * 95;
      this.burstParticles.push({
        x: mx,
        y: my,
        vx: Math.cos(ang) * spd,
        vy: Math.sin(ang) * spd - 35,
        size: 10 + Math.random() * 14,
        life: 1.0,
        decay: 1.05 + Math.random() * 0.55,
        palette: PALETTE[i % PALETTE.length],
      });
    }
  }

  _drawFourPointStar(ctx, x, y, r, palette, alpha, rot = 0) {
    if (alpha <= 0.01 || r <= 0.5) return;
    ctx.save();
    ctx.translate(x, y);
    ctx.rotate(rot);
    ctx.globalAlpha = alpha;

    // Soft halo
    const grad = ctx.createRadialGradient(0, 0, 0, 0, 0, r * 1.45);
    grad.addColorStop(0, palette.glow);
    grad.addColorStop(1, 'rgba(0,0,0,0)');
    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.arc(0, 0, r * 1.45, 0, Math.PI * 2);
    ctx.fill();

    // Crisp 4-point diamond star (matching character sheet motif)
    const inner = r * 0.28;
    const starGrad = ctx.createLinearGradient(0, -r, 0, r);
    starGrad.addColorStop(0, palette.core);
    starGrad.addColorStop(0.5, palette.mid);
    starGrad.addColorStop(1, '#ffffff');

    ctx.fillStyle = starGrad;
    ctx.beginPath();
    ctx.moveTo(0, -r);
    ctx.quadraticCurveTo(inner * 0.55, -inner * 0.55, r * 0.78, 0);
    ctx.quadraticCurveTo(inner * 0.55, inner * 0.55, 0, r);
    ctx.quadraticCurveTo(-inner * 0.55, inner * 0.55, -r * 0.78, 0);
    ctx.quadraticCurveTo(-inner * 0.55, -inner * 0.55, 0, -r);
    ctx.closePath();
    ctx.fill();

    // Subtle dark-indigo anime contour outline
    ctx.strokeStyle = 'rgba(72, 62, 138, 0.52)';
    ctx.lineWidth = Math.max(0.8, r * 0.06);
    ctx.stroke();

    // Bright center glint
    ctx.fillStyle = '#ffffff';
    ctx.beginPath();
    ctx.arc(0, 0, r * 0.14, 0, Math.PI * 2);
    ctx.fill();

    ctx.restore();
  }

  updateAndRender(dt, enabled, renderer, camera, parallaxX = 0, parallaxY = 0) {
    this.time += dt;
    const dpr = this.dpr || 1;

    this.bgCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
    this.fgCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
    this.bgCtx.clearRect(0, 0, this.bgCanvas.width / dpr, this.bgCanvas.height / dpr);
    this.fgCtx.clearRect(0, 0, this.fgCanvas.width / dpr, this.fgCanvas.height / dpr);

    // Update interactive burst stars regardless of ambient toggle
    for (let i = this.burstParticles.length - 1; i >= 0; i--) {
      const p = this.burstParticles[i];
      p.x += p.vx * dt;
      p.y += p.vy * dt;
      p.vy += 85 * dt;
      p.life -= p.decay * dt;
      if (p.life <= 0) {
        this.burstParticles.splice(i, 1);
        continue;
      }
      const pos = renderer.masterToScreen(p.x, p.y, camera);
      this._drawFourPointStar(
        this.fgCtx,
        pos.x,
        pos.y,
        p.size * pos.scale * (0.4 + 0.6 * p.life),
        p.palette,
        Math.min(1, p.life * 1.4),
        (1 - p.life) * 0.5
      );
    }

    if (!enabled) return;

    // 1. Background floating 4-point pastel stars
    for (const s of this.bgStars) {
      const floatY = Math.sin(this.time * s.speed + s.phase) * 18;
      const floatX = Math.cos(this.time * s.speed * 0.7 + s.phase) * 10;
      const pulse = 0.76 + 0.24 * Math.sin(this.time * (1.8 * s.speed) + s.phase);

      const mx = s.baseX + floatX - parallaxX * 26 * s.depth;
      const my = s.baseY + floatY - parallaxY * 18 * s.depth;
      const pos = renderer.masterToScreen(mx, my, camera);
      this._drawFourPointStar(
        this.bgCtx,
        pos.x,
        pos.y,
        s.size * pos.scale * (0.88 + 0.16 * pulse),
        s.palette,
        0.55 + 0.4 * pulse,
        Math.sin(this.time * 0.6 + s.phase) * 0.08
      );
    }

    // 2. Foreground cosmic dust & mini sparkles
    for (const sp of this.fgSparkles) {
      sp.x += sp.vx * dt;
      sp.y += sp.vy * dt;
      if (sp.y < 30) {
        sp.y = 1490;
        sp.x = 120 + Math.random() * 912;
      }
      if (sp.x < 60) sp.x = 1090;
      if (sp.x > 1090) sp.x = 60;

      const twinkle = 0.25 + 0.75 * Math.pow(0.5 + 0.5 * Math.sin(this.time * 2.6 + sp.phase), 2);
      const pos = renderer.masterToScreen(
        sp.x + parallaxX * 14,
        sp.y + parallaxY * 10,
        camera
      );
      if (sp.isDiamond) {
        this._drawFourPointStar(
          this.fgCtx,
          pos.x,
          pos.y,
          sp.size * pos.scale,
          sp.palette,
          twinkle * 0.65
        );
      } else {
        this.fgCtx.save();
        this.fgCtx.globalAlpha = twinkle * 0.55;
        this.fgCtx.fillStyle = sp.palette.mid;
        this.fgCtx.beginPath();
        this.fgCtx.arc(pos.x, pos.y, Math.max(1.2, sp.size * 0.28 * pos.scale), 0, Math.PI * 2);
        this.fgCtx.fill();
        this.fgCtx.restore();
      }
    }
  }

  /**
   * Draw subtle interactive glowing star-ring drag handles around hands when hovered, dragged, or pinned.
   */
  drawHandHandles(renderer, camera, joints, uiState) {
    const ctx = this.fgCtx;
    const dpr = this.dpr || 1;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    for (const side of ['L', 'R']) {
      const isDragging = uiState.dragHand === side;
      const isHovered = uiState.hoverHand === side;
      const isPinned = Boolean(uiState.pinnedHands && uiState.pinnedHands[side]);
      if (!isDragging && !isHovered && !isPinned) continue;

      const j = side === 'L' ? joints.handL : joints.handR;
      const pos = renderer.masterToScreen(j.x, j.y, camera);
      const pulse = 0.5 + 0.5 * Math.sin(this.time * 5.0);
      const radius = Math.max(15, 24 * pos.scale) * (isDragging ? 1.15 : 1.0 + 0.08 * pulse);

      ctx.save();
      ctx.translate(pos.x, pos.y);

      // Soft radial aura
      const glowColor = isDragging
        ? 'rgba(251, 191, 36, 0.36)'
        : isPinned
        ? 'rgba(244, 114, 182, 0.28)'
        : 'rgba(167, 139, 250, 0.28)';
      const grad = ctx.createRadialGradient(0, 0, radius * 0.2, 0, 0, radius * 1.5);
      grad.addColorStop(0, glowColor);
      grad.addColorStop(1, 'rgba(0,0,0,0)');
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.arc(0, 0, radius * 1.5, 0, Math.PI * 2);
      ctx.fill();

      // Dashed rotating outer star ring
      ctx.save();
      ctx.rotate(this.time * (isDragging ? 1.8 : 0.7));
      ctx.strokeStyle = isDragging
        ? 'rgba(254, 240, 138, 0.92)'
        : isPinned
        ? 'rgba(249, 168, 212, 0.85)'
        : 'rgba(196, 181, 253, 0.82)';
      ctx.lineWidth = isDragging ? 2.2 : 1.6;
      ctx.setLineDash([5, 4]);
      ctx.beginPath();
      ctx.arc(0, 0, radius, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();

      // Center 4-point mini star
      this._drawFourPointStar(
        ctx,
        0,
        0,
        isDragging ? 8.5 : 6.5,
        isDragging ? PALETTE[3] : isPinned ? PALETTE[2] : PALETTE[1],
        0.92,
        this.time * 0.8
      );

      // Tiny pill hint label
      const label = isDragging ? '松手放置' : isPinned ? '已锁定 · 拖动调整' : '拖手抬臂 (IK)';
      ctx.font = '600 11px "Segoe UI", "PingFang SC", sans-serif';
      const tw = ctx.measureText(label).width + 14;
      const ly = radius + 16;
      ctx.fillStyle = 'rgba(14, 17, 32, 0.84)';
      ctx.strokeStyle = 'rgba(167, 139, 250, 0.45)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.roundRect(-tw / 2, ly - 10, tw, 20, 10);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = '#eef1ff';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(label, 0, ly);

      ctx.restore();
    }
  }
}
