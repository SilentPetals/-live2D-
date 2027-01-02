/**
 * Hakimi Live2D Studio — Custom WebGL2 2D Deformable Mesh Renderer
 *
 * Features:
 * - Zero external dependencies, 60fps real-time mesh vertex updates
 * - Tightly crops each 1152x1536 PNG layer into its bounding box + padding
 *   for fast GPU upload & compact VRAM usage
 * - Premultiplied alpha upload + blending for halo-free crisp anime edges
 * - Hardware stencil masking so deformed irises stay strictly clipped inside
 *   their deformed sclera (eye white) during gaze tracking & blinking
 * - Live colored triangle wireframe overlay + bone/pivot gizmo overlay
 */

import { CANVAS_W, CANVAS_H, CATEGORY_COLORS } from './config.js';

const VERT_TEX = `#version 300 es
precision highp float;
layout(location = 0) in vec2 aPos;
layout(location = 1) in vec2 aUv;

uniform vec2 uViewport;
uniform vec2 uFocus;
uniform float uZoom;

out vec2 vUv;

void main() {
  // Convert master pixel space (0..1152, 0..1536) into camera-centered pixels
  vec2 delta = (aPos - uFocus) * uZoom;
  vec2 ndc = vec2(
    delta.x / (uViewport.x * 0.5),
    -delta.y / (uViewport.y * 0.5)
  );
  gl_Position = vec4(ndc, 0.0, 1.0);
  vUv = aUv;
}
`;

const FRAG_TEX = `#version 300 es
precision highp float;
in vec2 vUv;

uniform sampler2D uTex;
uniform float uOpacity;
uniform float uAlphaDiscard;
uniform vec3 uTint;

out vec4 outColor;

void main() {
  vec4 c = texture(uTex, vUv);
  if (uAlphaDiscard > 0.0 && c.a < uAlphaDiscard) {
    discard;
  }
  // Premultiplied alpha: scale both rgb and a by uOpacity
  outColor = vec4(c.rgb * uTint, c.a) * uOpacity;
}
`;

const VERT_LINE = `#version 300 es
precision highp float;
layout(location = 0) in vec2 aPos;

uniform vec2 uViewport;
uniform vec2 uFocus;
uniform float uZoom;

void main() {
  vec2 delta = (aPos - uFocus) * uZoom;
  vec2 ndc = vec2(
    delta.x / (uViewport.x * 0.5),
    -delta.y / (uViewport.y * 0.5)
  );
  gl_Position = vec4(ndc, 0.0, 1.0);
  gl_PointSize = 5.0;
}
`;

const FRAG_LINE = `#version 300 es
precision highp float;
uniform vec4 uColor;
out vec4 outColor;

void main() {
  outColor = vec4(uColor.rgb * uColor.a, uColor.a);
}
`;

function compileShader(gl, type, source) {
  const sh = gl.createShader(type);
  gl.shaderSource(sh, source);
  gl.compileShader(sh);
  if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
    const info = gl.getShaderInfoLog(sh);
    gl.deleteShader(sh);
    throw new Error(`Shader compile error: ${info}`);
  }
  return sh;
}

function createProgram(gl, vsSrc, fsSrc) {
  const vs = compileShader(gl, gl.VERTEX_SHADER, vsSrc);
  const fs = compileShader(gl, gl.FRAGMENT_SHADER, fsSrc);
  const prog = gl.createProgram();
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    const info = gl.getProgramInfoLog(prog);
    gl.deleteProgram(prog);
    throw new Error(`Program link error: ${info}`);
  }
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  return prog;
}

export class DeformableLayer {
  constructor(gl, spec, bbox, image) {
    this.gl = gl;
    this.id = spec.id;
    this.label = spec.label;
    this.category = spec.category;
    this.spec = spec;
    this.visible = true;
    this.opacity = 1.0;
    this.tint = [1, 1, 1];
    this.wireColor = CATEGORY_COLORS[spec.category] || [0.5, 0.9, 1.0, 0.75];

    const maxW = spec.canvasW ?? CANVAS_W;
    const maxH = spec.canvasH ?? CANVAS_H;
    const pad = spec.pad ?? 8;
    const x0 = Math.max(0, Math.floor(bbox[0]) - pad);
    const y0 = Math.max(0, Math.floor(bbox[1]) - pad);
    const x1 = Math.min(maxW, Math.ceil(bbox[2]) + pad);
    const y1 = Math.min(maxH, Math.ceil(bbox[3]) + pad);

    this.rect = { x0, y0, x1, y1, w: x1 - x0, h: y1 - y0 };
    this.bbox = bbox;
    this.cols = spec.cols;
    this.rows = spec.rows;
    this.parentHandId = spec.parentHandId || null;
    this.internal = !!spec.internal;

    // Upload cropped sub-image into WebGL2 texture & collect alpha mask for silhouette-trimmed mesh
    const { texture, alphaData } = this._createCroppedTexture(gl, image, this.rect);
    this.texture = texture;

    // Build rest-pose grid vertices, UVs, and silhouette-trimmed triangle/wireframe indices
    const numVerts = (this.cols + 1) * (this.rows + 1);
    this.numVerts = numVerts;
    this.restPos = new Float32Array(numVerts * 2);
    this.deformedPos = new Float32Array(numVerts * 2);
    this.uvs = new Float32Array(numVerts * 2);

    let vi = 0;
    for (let r = 0; r <= this.rows; r++) {
      const v = r / this.rows;
      const y = y0 + v * this.rect.h;
      for (let c = 0; c <= this.cols; c++) {
        const u = c / this.cols;
        const x = x0 + u * this.rect.w;
        this.restPos[vi * 2] = x;
        this.restPos[vi * 2 + 1] = y;
        this.deformedPos[vi * 2] = x;
        this.deformedPos[vi * 2 + 1] = y;
        this.uvs[vi * 2] = u;
        this.uvs[vi * 2 + 1] = v;
        vi++;
      }
    }

    // Check which cells contain visible pixels (with generous 6px safety margin so zero AA pixels are clipped)
    const w = this.rect.w;
    const h = this.rect.h;
    const cellHasAlpha = (c, r) => {
      const px0 = Math.max(0, Math.floor((c / this.cols) * w) - 6);
      const px1 = Math.min(w - 1, Math.ceil(((c + 1) / this.cols) * w) + 6);
      const py0 = Math.max(0, Math.floor((r / this.rows) * h) - 6);
      const py1 = Math.min(h - 1, Math.ceil(((r + 1) / this.rows) * h) + 6);
      const step = Math.max(1, Math.floor(Math.min(px1 - px0, py1 - py0) / 16));
      for (let py = py0; py <= py1; py += step) {
        const rowOff = py * w * 4;
        for (let px = px0; px <= px1; px += step) {
          if (alphaData[rowOff + px * 4 + 3] > 6) return true;
        }
      }
      return false;
    };

    const triIndices = [];
    const edgeSet = new Set();
    const lineIndices = [];
    const addEdge = (a, b) => {
      const key = a < b ? (a << 16) | b : (b << 16) | a;
      if (!edgeSet.has(key)) {
        edgeSet.add(key);
        lineIndices.push(a, b);
      }
    };

    const stride = this.cols + 1;
    const skipPrune = !!spec.noAlphaPrune;
    for (let r = 0; r < this.rows; r++) {
      for (let c = 0; c < this.cols; c++) {
        if (!skipPrune && !cellHasAlpha(c, r)) continue;
        const i0 = r * stride + c;
        const i1 = i0 + 1;
        const i2 = i0 + stride;
        const i3 = i2 + 1;

        // Alternate diagonal orientation for symmetric bending
        if ((r + c) % 2 === 0) {
          triIndices.push(i0, i2, i1, i1, i2, i3);
          addEdge(i0, i1);
          addEdge(i0, i2);
          addEdge(i1, i2);
          addEdge(i1, i3);
          addEdge(i2, i3);
        } else {
          triIndices.push(i0, i2, i3, i0, i3, i1);
          addEdge(i0, i1);
          addEdge(i0, i2);
          addEdge(i0, i3);
          addEdge(i1, i3);
          addEdge(i2, i3);
        }
      }
    }

    this.triCount = triIndices.length;
    this.lineCount = lineIndices.length;

    // Create VAO and buffers
    this.vao = gl.createVertexArray();
    gl.bindVertexArray(this.vao);

    this.posBuffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.posBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, this.deformedPos, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);

    this.uvBuffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.uvBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, this.uvs, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 2, gl.FLOAT, false, 0, 0);

    this.triEbo = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.triEbo);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint16Array(triIndices), gl.STATIC_DRAW);

    this.lineEbo = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.lineEbo);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint16Array(lineIndices), gl.STATIC_DRAW);

    gl.bindVertexArray(null);
  }

  _createCroppedTexture(gl, image, rect) {
    const tmp = document.createElement('canvas');
    tmp.width = rect.w;
    tmp.height = rect.h;
    const ctx = tmp.getContext('2d', { willReadFrequently: true });
    ctx.drawImage(image, rect.x0, rect.y0, rect.w, rect.h, 0, 0, rect.w, rect.h);
    const alphaData = ctx.getImageData(0, 0, rect.w, rect.h).data;

    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, tmp);
    gl.generateMipmap(gl.TEXTURE_2D);
    gl.bindTexture(gl.TEXTURE_2D, null);
    return { texture: tex, alphaData };
  }

  setTexture(tex) {
    if (tex) this.texture = tex;
  }

  uploadDeformedPositions() {
    const gl = this.gl;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.posBuffer);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, this.deformedPos);
  }
}

export class WebGLMeshRenderer {
  constructor(canvas) {
    this.canvas = canvas;
    const gl = canvas.getContext('webgl2', {
      alpha: true,
      antialias: true,
      stencil: true,
      premultipliedAlpha: true,
      preserveDrawingBuffer: false,
    });
    if (!gl) {
      throw new Error('WebGL2 is required for Hakimi Live2D Studio.');
    }
    this.gl = gl;

    this.texProg = createProgram(gl, VERT_TEX, FRAG_TEX);
    this.lineProg = createProgram(gl, VERT_LINE, FRAG_LINE);

    this.uTex = {
      viewport: gl.getUniformLocation(this.texProg, 'uViewport'),
      focus: gl.getUniformLocation(this.texProg, 'uFocus'),
      zoom: gl.getUniformLocation(this.texProg, 'uZoom'),
      tex: gl.getUniformLocation(this.texProg, 'uTex'),
      opacity: gl.getUniformLocation(this.texProg, 'uOpacity'),
      alphaDiscard: gl.getUniformLocation(this.texProg, 'uAlphaDiscard'),
      tint: gl.getUniformLocation(this.texProg, 'uTint'),
    };

    this.uLine = {
      viewport: gl.getUniformLocation(this.lineProg, 'uViewport'),
      focus: gl.getUniformLocation(this.lineProg, 'uFocus'),
      zoom: gl.getUniformLocation(this.lineProg, 'uZoom'),
      color: gl.getUniformLocation(this.lineProg, 'uColor'),
    };

    // Gizmo buffer for bone/pivot visualization in Mesh view
    this.gizmoVao = gl.createVertexArray();
    this.gizmoBuf = gl.createBuffer();
    gl.bindVertexArray(this.gizmoVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.gizmoBuf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(256), gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    gl.bindVertexArray(null);

    this.layers = [];
    this.layerMap = new Map();
    this.dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.cssWidth = 800;
    this.cssHeight = 600;
    this.resize();
  }

  resize() {
    const rect = this.canvas.getBoundingClientRect();
    this.dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.cssWidth = Math.max(1, rect.width);
    this.cssHeight = Math.max(1, rect.height);
    const pxW = Math.round(this.cssWidth * this.dpr);
    const pxH = Math.round(this.cssHeight * this.dpr);
    if (this.canvas.width !== pxW || this.canvas.height !== pxH) {
      this.canvas.width = pxW;
      this.canvas.height = pxH;
    }
    this.gl.viewport(0, 0, this.canvas.width, this.canvas.height);
  }

  addLayer(spec, bbox, image) {
    const layer = new DeformableLayer(this.gl, spec, bbox, image);
    this.layers.push(layer);
    this.layerMap.set(spec.id, layer);
    return layer;
  }

  insertLayerBefore(beforeId, spec, bbox, image) {
    const layer = new DeformableLayer(this.gl, spec, bbox, image);
    const idx = this.layers.findIndex((l) => l.id === beforeId);
    if (idx >= 0) {
      this.layers.splice(idx, 0, layer);
    } else {
      this.layers.push(layer);
    }
    this.layerMap.set(spec.id, layer);
    return layer;
  }

  uploadTexture(image) {
    const gl = this.gl;
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, image);
    gl.generateMipmap(gl.TEXTURE_2D);
    gl.bindTexture(gl.TEXTURE_2D, null);
    return tex;
  }

  getLayer(id) {
    return this.layerMap.get(id);
  }

  /**
   * Compute effective pixel scale so zoom = 1.0 fits full character height cleanly in viewport
   */
  getEffectiveZoom(camera) {
    const baseFit = Math.min(
      this.cssWidth / (CANVAS_W * 0.85),
      this.cssHeight / (CANVAS_H * 1.02)
    );
    return baseFit * camera.zoom;
  }

  /**
   * Convert screen CSS coordinates (relative to canvas) to master 1152x1536 coordinates
   */
  screenToMaster(sx, sy, camera) {
    const effZoom = this.getEffectiveZoom(camera);
    const mx = camera.focusX + (sx - this.cssWidth * 0.5) / effZoom;
    const my = camera.focusY + (sy - this.cssHeight * 0.5) / effZoom;
    return { x: mx, y: my };
  }

  /**
   * Convert master 1152x1536 coordinates to screen CSS coordinates
   */
  masterToScreen(mx, my, camera) {
    const effZoom = this.getEffectiveZoom(camera);
    return {
      x: this.cssWidth * 0.5 + (mx - camera.focusX) * effZoom,
      y: this.cssHeight * 0.5 + (my - camera.focusY) * effZoom,
      scale: effZoom,
    };
  }

  render(camera, options = {}) {
    const gl = this.gl;
    const {
      showWireframe = false,
      wireframeOnly = false,
      wireframeOpacity = 1.0,
      textureOpacity = 1.0,
      highlightLayerId = null,
      boneLines = null,
    } = options;

    const effZoom = this.getEffectiveZoom(camera);

    gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    gl.clearColor(0, 0, 0, 0);
    gl.clearStencil(0);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.disable(gl.DEPTH_TEST);
    gl.enable(gl.STENCIL_TEST);
    gl.stencilMask(0xff);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.STENCIL_BUFFER_BIT);
    gl.disable(gl.STENCIL_TEST);

    // 1. Textured deformable layers pass
    if (!wireframeOnly && textureOpacity > 0.002) {
      gl.useProgram(this.texProg);
      gl.uniform2f(this.uTex.viewport, this.cssWidth, this.cssHeight);
      gl.uniform2f(this.uTex.focus, camera.focusX, camera.focusY);
      gl.uniform1f(this.uTex.zoom, effZoom);
      gl.uniform1i(this.uTex.tex, 0);

      for (const layer of this.layers) {
        if (!layer.visible || layer.opacity <= 0.002) continue;

        const spec = layer.spec;
        let useStencil = false;
        let alphaDiscard = 0.0;

        if (spec.stencilWrite) {
          useStencil = true;
          alphaDiscard = 0.14;
          gl.enable(gl.STENCIL_TEST);
          gl.stencilMask(0xff);
          gl.stencilFunc(gl.ALWAYS, spec.stencilWrite, 0xff);
          gl.stencilOp(gl.KEEP, gl.KEEP, gl.REPLACE);
        } else if (spec.stencilTest) {
          // Only apply sclera clip mask if the mask source layer is actually visible
          const maskLayer = this.layerMap.get(spec.maskSource);
          if (maskLayer && maskLayer.visible && maskLayer.opacity > 0.01) {
            useStencil = true;
            gl.enable(gl.STENCIL_TEST);
            gl.stencilMask(0x00);
            gl.stencilFunc(gl.EQUAL, spec.stencilTest, 0xff);
            gl.stencilOp(gl.KEEP, gl.KEEP, gl.KEEP);
          }
        }

        const isMatchHighlight =
          highlightLayerId &&
          (highlightLayerId === layer.id || highlightLayerId === layer.parentHandId);
        const dimFactor =
          highlightLayerId && !isMatchHighlight ? 0.32 : 1.0;

        gl.uniform1f(this.uTex.opacity, layer.opacity * dimFactor * textureOpacity);
        gl.uniform1f(this.uTex.alphaDiscard, alphaDiscard);
        gl.uniform3f(
          this.uTex.tint,
          layer.tint[0],
          layer.tint[1],
          layer.tint[2]
        );

        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, layer.texture);
        gl.bindVertexArray(layer.vao);
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, layer.triEbo);
        gl.drawElements(gl.TRIANGLES, layer.triCount, gl.UNSIGNED_SHORT, 0);

        if (useStencil) {
          gl.disable(gl.STENCIL_TEST);
          gl.stencilMask(0xff);
        }
      }
    }

    // 2. Real-time Wireframe Mesh Overlay (and optional highlight outline)
    if ((showWireframe && wireframeOpacity > 0.004) || highlightLayerId) {
      gl.useProgram(this.lineProg);
      gl.uniform2f(this.uLine.viewport, this.cssWidth, this.cssHeight);
      gl.uniform2f(this.uLine.focus, camera.focusX, camera.focusY);
      gl.uniform1f(this.uLine.zoom, effZoom);

      for (const layer of this.layers) {
        if (!layer.visible || layer.opacity <= 0.02) continue;
        const isHighlighted =
          highlightLayerId &&
          (highlightLayerId === layer.id || highlightLayerId === layer.parentHandId);
        if ((!showWireframe || wireframeOpacity <= 0.004) && !isHighlighted) continue;

        const c = isHighlighted
          ? [1.0, 0.96, 0.42, 0.95]
          : [
              layer.wireColor[0],
              layer.wireColor[1],
              layer.wireColor[2],
              layer.wireColor[3] * wireframeOpacity,
            ];
        gl.uniform4f(this.uLine.color, c[0], c[1], c[2], c[3]);
        gl.bindVertexArray(layer.vao);
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, layer.lineEbo);
        gl.drawElements(gl.LINES, layer.lineCount, gl.UNSIGNED_SHORT, 0);
      }

      // Optional bone & pivot skeleton overlay
      if (showWireframe && wireframeOpacity > 0.004 && boneLines && boneLines.length >= 4) {
        const arr = new Float32Array(boneLines);
        gl.bindVertexArray(this.gizmoVao);
        gl.bindBuffer(gl.ARRAY_BUFFER, this.gizmoBuf);
        gl.bufferData(gl.ARRAY_BUFFER, arr, gl.DYNAMIC_DRAW);
        gl.uniform4f(this.uLine.color, 1.0, 0.92, 0.38, 0.92 * wireframeOpacity);
        gl.drawArrays(gl.LINES, 0, arr.length / 2);
        gl.uniform4f(this.uLine.color, 1.0, 1.0, 1.0, 1.0 * wireframeOpacity);
        gl.drawArrays(gl.POINTS, 0, arr.length / 2);
      }
    }

    gl.bindVertexArray(null);
  }
}
