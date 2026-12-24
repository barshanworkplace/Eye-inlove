(() => {
  'use strict';

  const ASSET_PATH = 'assets/reference.webp';
  const CUSTOM_MUSIC_PATH = 'hoke_ruposh.mp3';
  const RAMP = " .':-~=+*oxO0#%@";

  const CLOUD_END = 2.2;
  const TRANSITION_END = 4.2;

  // Exact eye landmarks on the 1576x1822 portrait (natural head tilt ~ -14.4 deg)
  const EYE_TILT = -0.251;
  const COS_T = Math.cos(EYE_TILT);
  const SIN_T = Math.sin(EYE_TILT);
  const EYES = [
    { cx: 0.333, cy: 0.422, hw: 0.088, hh: 0.044, irisR: 0.036 },
    { cx: 0.629, cy: 0.346, hw: 0.082, hh: 0.044, irisR: 0.036 }
  ];

  // DOM
  const loader = document.getElementById('loader');
  const canvas = document.getElementById('ascii-canvas');
  const ctx = canvas.getContext('2d', { alpha: false });

  // Grid & precomputed buffers
  let W = 0;
  let H = 0;
  let COLS = 0;
  let ROWS = 0;
  let cw = 8;
  let ch = 12;
  let fontSize = 10;

  let cropOx = 0;
  let cropOy = 0;
  let fitW = 1;
  let fitH = 1;

  let baseRgb = null;
  let GX = null;
  let GY = null;
  let FX = null;
  let FY = null;
  let FRAD = null;
  let DEPTH = null;
  let sourceImage = null;

  let startTime = performance.now();
  let lastRenderTime = 0;
  let mainMusicStarted = false;

  function clamp01(v) {
    return v < 0 ? 0 : v > 1 ? 1 : v;
  }

  function ss(a, b, x) {
    const denom = b - a;
    if (denom === 0) return 0;
    const k = clamp01((x - a) / denom);
    return k * k * (3 - 2 * k);
  }

  function smoother(a, b, x) {
    const denom = b - a;
    if (denom === 0) return 0;
    const k = clamp01((x - a) / denom);
    return k * k * k * (k * (k * 6 - 15) + 10);
  }

  function buildGrid() {
    W = window.visualViewport ? Math.round(window.visualViewport.width) : window.innerWidth;
    H = window.visualViewport ? Math.round(window.visualViewport.height) : window.innerHeight;
    const dpr = Math.min(window.devicePixelRatio || 1, 1.5);
    canvas.width = Math.round(W * dpr);
    canvas.height = Math.round(H * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    fontSize = W < 640
      ? Math.max(5, Math.min(7, Math.round(W / 62)))
      : Math.max(7, Math.min(10, Math.round(Math.max(W, H) / 155)));
    ctx.font = `bold ${fontSize}px Consolas, Menlo, "DejaVu Sans Mono", monospace`;
    ctx.textBaseline = 'top';
    cw = Math.max(4, Math.ceil(ctx.measureText('M').width));
    ch = Math.max(7, Math.ceil(fontSize * 1.18));

    COLS = Math.max(40, Math.floor(W / cw));
    ROWS = Math.max(24, Math.floor(H / ch));
    const N = COLS * ROWS;

    const srcW = sourceImage.naturalWidth || 1576;
    const srcH = sourceImage.naturalHeight || 1822;
    const gridAspect = (COLS * cw) / (ROWS * ch);
    const srcAspect = srcW / srcH;

    if (gridAspect < 1.05) {
      // Portrait mobile/tablet: fit full width so whole face & eyes fit cleanly
      fitW = COLS;
      fitH = Math.max(1, Math.round((fitW * cw / srcAspect) / ch));
    } else {
      // Landscape/desktop: fit full portrait height cleanly centered
      fitH = ROWS;
      fitW = Math.max(1, Math.round((ROWS * ch * srcAspect) / cw));
    }

    cropOx = Math.floor((fitW - COLS) / 2);
    cropOy = Math.floor((fitH - ROWS) / 2);

    const off = document.createElement('canvas');
    off.width = COLS;
    off.height = ROWS;
    const octx = off.getContext('2d');
    octx.fillStyle = '#000000';
    octx.fillRect(0, 0, COLS, ROWS);
    octx.drawImage(sourceImage, 0, 0, srcW, srcH, -cropOx, -cropOy, fitW, fitH);
    const pixels = octx.getImageData(0, 0, COLS, ROWS).data;

    baseRgb = new Float32Array(N * 3);
    for (let i = 0; i < N; i++) {
      baseRgb[i * 3] = pixels[i * 4] / 255;
      baseRgb[i * 3 + 1] = pixels[i * 4 + 1] / 255;
      baseRgb[i * 3 + 2] = pixels[i * 4 + 2] / 255;
    }

    GX = new Float32Array(N);
    GY = new Float32Array(N);
    FX = new Float32Array(N);
    FY = new Float32Array(N);
    FRAD = new Float32Array(N);
    DEPTH = new Float32Array(N);

    const aspectX = Math.max(1, gridAspect);
    const aspectY = gridAspect < 1 ? 1 / gridAspect : 1;

    for (let r = 0; r < ROWS; r++) {
      const gy = (r + 0.5 + cropOy) / fitH;
      const fy = (r / Math.max(1, ROWS - 1)) * 2 - 1;
      for (let c = 0; c < COLS; c++) {
        const idx = r * COLS + c;
        const gx = (c + 0.5 + cropOx) / fitW;
        const fx = (c / Math.max(1, COLS - 1)) * 2 - 1;
        GX[idx] = gx;
        GY[idx] = gy;
        FX[idx] = fx;
        FY[idx] = fy;
        FRAD[idx] = Math.hypot(fx * aspectX, fy * aspectY);

        const faceR2 = ((gx - 0.48) / 0.30) ** 2 + ((gy - 0.46) / 0.30) ** 2;
        const noseR2 = ((gx - 0.50) / 0.10) ** 2 + ((gy - 0.46) / 0.18) ** 2;
        DEPTH[idx] = 0.70 * Math.exp(-faceR2) + 0.30 * Math.exp(-noseR2);
      }
    }
  }

  function camera3d(t) {
    // Gently zoom toward her eyes after reveal and breathe smoothly
    const easeIn = smoother(0.0, 3.2, t);
    return {
      yaw: 0.024 * Math.sin(t * 0.36),
      pitch: 0.014 * Math.sin(t * 0.25 + 0.7),
      tilt: 0.014 * Math.sin(t * 0.36 + 0.4),
      zoom: 1.04 + 0.16 * easeIn + 0.025 * Math.sin(t * 0.28)
    };
  }

  function look(t) {
    // Smooth, aligned gaze along the natural tilted eye axis
    const cyc = t % 12.0;
    const leftGlance = -0.011 * smoother(1.6, 2.7, cyc) * (1.0 - smoother(3.9, 4.9, cyc));
    const rightGlance = 0.011 * smoother(5.4, 6.5, cyc) * (1.0 - smoother(7.9, 8.9, cyc));
    const upGlance = -0.004 * smoother(5.6, 6.6, cyc) * (1.0 - smoother(7.8, 8.8, cyc));
    const rawX = leftGlance + rightGlance + 0.002 * Math.sin(t * 0.45);
    const rawY = upGlance + 0.0015 * Math.sin(t * 0.65 + 0.6);
    // Rotate glance vector to align with her -14.4 deg eye line
    return {
      lx: rawX * COS_T - rawY * SIN_T,
      ly: rawX * SIN_T + rawY * COS_T
    };
  }

  function blinkAmount(t) {
    const cyc = t % 12.0;
    let close = 0;
    for (const at of [3.2, 8.6]) {
      const down = smoother(at - 0.26, at, cyc);
      const up = 1.0 - smoother(at + 0.08, at + 0.44, cyc);
      close = Math.max(close, down * up);
    }
    return clamp01(close);
  }

  // ---- Audio engine (hoke_ruposh.mp3) -------------------------------------
  class AmbientAudio {
    constructor() {
      this.enabled = true;
      this.unlocked = false;
      this.customAudio = new Audio(CUSTOM_MUSIC_PATH);
      this.customAudio.loop = true;
      this.customAudio.preload = 'auto';
      this.customAudio.volume = 0.7;
    }

    unlockFromGesture() {
      if (!this.enabled || this.unlocked) return;
      const p = this.customAudio.play();
      if (p && typeof p.then === 'function') {
        p.then(() => {
          this.unlocked = true;
          if (!mainMusicStarted) {
            this.customAudio.pause();
            this.customAudio.currentTime = 0;
          }
        }).catch(() => {});
      }
    }

    startMain() {
      if (!this.enabled) return;
      this.customAudio.currentTime = 0;
      this.customAudio.muted = false;
      const p = this.customAudio.play();
      if (p && typeof p.then === 'function') {
        p.then(() => {
          this.unlocked = true;
        }).catch(() => {});
      }
    }
  }

  const audio = new AmbientAudio();
  const buckets = new Map();

  function render(nowMs) {
    if (nowMs - lastRenderTime < 28) {
      requestAnimationFrame(render);
      return;
    }
    lastRenderTime = nowMs;

    const t = (nowMs - startTime) * 0.001;

    if (!mainMusicStarted && t >= CLOUD_END) {
      mainMusicStarted = true;
      audio.startMain();
    }

    const isCloudOnly = t <= CLOUD_END;
    const isTransition = t > CLOUD_END && t < TRANSITION_END;
    const expandP = isCloudOnly ? smoother(0, CLOUD_END, t) : 1;
    const cloudRadius = expandP * 1.85;

    let prog = 1;
    let threshold = 0;
    let revealFade = 1;
    let faceFade = 1;
    if (isTransition) {
      prog = ss(CLOUD_END, TRANSITION_END, t);
      threshold = -0.45 + prog * 2.65;
      revealFade = ss(0, 0.35, prog);
      faceFade = ss(0.05, 0.75, prog);
    }

    const animT = Math.max(0, t - CLOUD_END);
    const cam = camera3d(animT);
    const ct = Math.cos(cam.tilt);
    const st = Math.sin(cam.tilt);
    const { lx: lookX, ly: lookY } = look(animT);
    const close = blinkAmount(animT);

    buckets.clear();

    for (let r = 0; r < ROWS; r++) {
      const pyPos = r * ch;
      for (let c = 0; c < COLS; c++) {
        const i = r * COLS + c;
        const fx = FX[i];
        const fy = FY[i];
        const frad = FRAD[i];

        let cloudLum = 0;
        let cr = 0;
        let cg = 0;
        let cb = 0;
        if (isCloudOnly || isTransition) {
          const d1 = Math.sin(fx * 3.1 - t * 0.85 + Math.cos(fy * 2.4 + t * 0.35));
          const d2 = Math.sin(fx * 5.7 - t * 1.35 + fy * 4.2 + 1.4) * 0.55;
          const d3 = Math.cos(fx * 9.3 - t * 1.9 - fy * 6.8) * 0.28;
          cloudLum = Math.pow(clamp01((d1 + d2 + d3) * 0.34 + 0.5), 1.15);
          cr = 0.16 + cloudLum * (0.78 - 0.16);
          cg = 0.15 + cloudLum * (0.74 - 0.15);
          cb = 0.18 + cloudLum * (0.72 - 0.18);
        }

        let outLum = 0;
        let outR = 0;
        let outG = 0;
        let outB = 0;

        if (isCloudOnly) {
          const coreSigma = Math.max(0.03, 0.08 + expandP * 0.25);
          const coreGlow = Math.exp(-((frad / coreSigma) ** 2)) * (1 - expandP) * 0.65;
          const mask = ss(cloudRadius + 0.28, cloudRadius - 0.18, frad - cloudLum * 0.22);
          outLum = clamp01(cloudLum * mask + coreGlow);
          outR = outLum;
          outG = outLum;
          outB = outLum;
        } else {
          const gx = GX[i];
          const gy = GY[i];
          const depth = DEPTH[i];

          const px = 0.48;
          const py = 0.39;
          const dxC = (gx - px) / cam.zoom;
          const dyC = (gy - py) / cam.zoom;
          const persp = 1 + 0.06 * cam.yaw * (gx - px);
          const rxCam = dxC * ct - dyC * st;
          const ryCam = dxC * st + dyC * ct;

          const sx = px + rxCam * persp - cam.yaw * (depth - 0.35);
          const sy = py + ryCam - cam.pitch * (depth - 0.35);

          let wsx = sx;
          let wsy = sy;
          let lashDarken = 0;

          for (let e = 0; e < 2; e++) {
            const eye = EYES[e];
            const dx = sx - eye.cx;
            const dy = sy - eye.cy;
            const rx = dx * COS_T + dy * SIN_T;
            const ry = -dx * SIN_T + dy * COS_T;
            const lxNorm = Math.max(-1.5, Math.min(1.5, rx / eye.hw));

            if (Math.abs(lxNorm) < 1.05 && Math.abs(ry) < eye.hh * 1.9) {
              const arch = Math.sqrt(Math.max(0, 1 - lxNorm * lxNorm));
              const upperY = -eye.hh * 0.88 * arch;
              const lowerY = eye.hh * 0.78 * arch;
              const xFeather = ss(1.02, 0.78, Math.abs(lxNorm));

              if (Math.abs(lookX) > 1e-4 || Math.abs(lookY) > 1e-4) {
                // Aspect-corrected circular iris mask (0.865 portrait ratio)
                const irhoNorm = Math.hypot(rx / eye.irisR, ry / (eye.irisR * 0.865));
                const eyeOpen =
                  xFeather *
                  ss(upperY, upperY + eye.hh * 0.28, ry) *
                  ss(lowerY, lowerY - eye.hh * 0.28, ry);
                const gazeW = smoother(1.25, 0.72, irhoNorm) * eyeOpen;
                wsx -= lookX * gazeW;
                wsy -= lookY * gazeW;
              }

              if (close > 0.005 && xFeather > 0.01) {
                const lidLine = upperY + close * 0.84 * (lowerY - upperY);
                const lowerLine = lowerY - close * 0.16 * (lowerY - upperY);
                const topAnchor = upperY - eye.hh * 0.95;
                const botAnchor = lowerY + eye.hh * 0.35;

                let deltaRy = 0;
                if (ry > topAnchor && ry <= lidLine) {
                  const tLid = clamp01((ry - topAnchor) / Math.max(1e-4, lidLine - topAnchor));
                  const srcRy = topAnchor + tLid * Math.max(1e-4, upperY - topAnchor);
                  deltaRy = (srcRy - ry) * xFeather;
                } else if (ry > lidLine && ry < botAnchor) {
                  const tBot = clamp01((botAnchor - ry) / Math.max(1e-4, botAnchor - lidLine));
                  const botPull = ss(lowerLine - eye.hh * 0.25, lowerY, ry) * close * 0.35;
                  const srcRy = botAnchor - tBot * Math.max(1e-4, botAnchor - lowerY);
                  deltaRy = (srcRy - ry) * xFeather * botPull;
                }

                wsx -= deltaRy * SIN_T;
                wsy += deltaRy * COS_T;

                const crease =
                  Math.exp(-(((ry - lidLine) / (eye.hh * 0.09)) ** 2)) *
                  xFeather *
                  ss(0.05, 0.35, close) *
                  0.65;
                if (crease > lashDarken) lashDarken = crease;
              }
            }
          }

          const ix = Math.round(wsx * fitW - cropOx - 0.5);
          const iy = Math.round(wsy * fitH - cropOy - 0.5);

          let pr = 0;
          let pg = 0;
          let pb = 0;
          if (ix >= 0 && ix < COLS && iy >= 0 && iy < ROWS) {
            const sIdx = (iy * COLS + ix) * 3;
            const dark = 1 - lashDarken;
            pr = baseRgb[sIdx] * dark;
            pg = baseRgb[sIdx + 1] * dark;
            pb = baseRgb[sIdx + 2] * dark;
          }

          const inPhoto = ix >= 0 && ix < COLS && iy >= 0 && iy < ROWS;
          const pLumRaw = 0.299 * pr + 0.587 * pg + 0.114 * pb;
          // Smoothly blend outer photo borders into black + monochrome luminance curve
          const edgeFade =
            ss(0.0, 0.14, wsx) * ss(1.0, 0.86, wsx) *
            ss(0.0, 0.10, wsy) * ss(1.0, 0.90, wsy);
          const pLum = inPhoto
            ? (0.09 + 0.91 * Math.pow(clamp01(pLumRaw / 0.48), 0.65)) * edgeFade
            : 0;

          if (isTransition) {
            const parting = ss(threshold + 0.5, threshold - 0.5, frad - cloudLum * 0.35);
            const reveal = clamp01(parting * revealFade);
            outLum = cloudLum * (1 - reveal) + pLum * faceFade * reveal;
          } else {
            outLum = pLum;
          }
          outR = outLum;
          outG = outLum;
          outB = outLum;
        }

        const grain = (Math.random() - 0.5) * 0.064;
        outLum = clamp01(outLum + grain * ss(0, 0.18, outLum));

        const charIdx = Math.min(RAMP.length - 1, Math.floor(outLum * RAMP.length));
        const chChar = RAMP[charIdx];
        if (chChar === ' ') continue;

        const qv = (Math.floor(clamp01(0.18 + outLum * 0.82) * 255) >> 3) << 3;
        if (qv === 0) continue;

        const colorKey = (qv << 16) | (qv << 8) | qv;
        let list = buckets.get(colorKey);
        if (!list) {
          list = [];
          buckets.set(colorKey, list);
        }
        list.push(chChar, c * cw, pyPos);
      }
    }

    ctx.fillStyle = '#000000';
    ctx.fillRect(0, 0, W, H);

    buckets.forEach((list, key) => {
      const r = (key >> 16) & 255;
      const g = (key >> 8) & 255;
      const b = key & 255;
      ctx.fillStyle = `rgb(${r},${g},${b})`;
      for (let k = 0; k < list.length; k += 3) {
        ctx.fillText(list[k], list[k + 1], list[k + 2]);
      }
    });

    requestAnimationFrame(render);
  }

  async function init() {
    const img = new Image();
    img.src = ASSET_PATH;
    try {
      await img.decode();
    } catch (_) {
      loader.querySelector('.loader-text').textContent = 'Failed to load image';
      return;
    }

    sourceImage = img;
    buildGrid();
    loader.classList.add('is-hidden');
    startTime = performance.now();
    mainMusicStarted = false;
    requestAnimationFrame(render);

    const handleUnlockGesture = () => {
      audio.unlockFromGesture();
    };
    window.addEventListener('pointerdown', handleUnlockGesture);
    window.addEventListener('keydown', handleUnlockGesture);

    let resizeTimer = null;
    const handleResize = () => {
      clearTimeout(resizeTimer);
      resizeTimer = setTimeout(buildGrid, 150);
    };
    window.addEventListener('resize', handleResize);
    window.addEventListener('orientationchange', handleResize);
    if (window.visualViewport) {
      window.visualViewport.addEventListener('resize', handleResize);
    }
  }

  init();
})();
