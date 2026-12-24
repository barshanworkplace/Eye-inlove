(() => {
  'use strict';

  const ASSET_PATH = 'assets/reference.webp';
  const CUSTOM_MUSIC_PATH = 'hoke_ruposh.mp3';
  const RAMP = ' .:-~+*oxO#@';

  const CLOUD_END = 2.2;
  const TRANSITION_END = 4.2;

  // Exact eye landmarks on the cropped 1600x936 photo (tilted ~ -4.2 deg)
  const EYE_TILT = -0.074;
  const COS_T = Math.cos(EYE_TILT);
  const SIN_T = Math.sin(EYE_TILT);
  const EYES = [
    { cx: 0.249, cy: 0.568, hw: 0.118, hh: 0.088, irisR: 0.052 },
    { cx: 0.693, cy: 0.512, hw: 0.128, hh: 0.098, irisR: 0.058 }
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

  let baseRgb = null; // Float32Array (ROWS * COLS * 3)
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

  // ---- Math helpers -------------------------------------------------------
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

  // ---- Grid & reference sampling ------------------------------------------
  function buildGrid() {
    W = window.visualViewport ? Math.round(window.visualViewport.width) : window.innerWidth;
    H = window.visualViewport ? Math.round(window.visualViewport.height) : window.innerHeight;
    const dpr = Math.min(window.devicePixelRatio || 1, 1.5);
    canvas.width = Math.round(W * dpr);
    canvas.height = Math.round(H * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    // Responsive font size: keeps ~80-150 columns across mobile, tablet & desktop for fast 30-60 FPS
    fontSize = W < 640
      ? Math.max(6, Math.min(9, Math.round(W / 52)))
      : Math.max(9, Math.min(14, Math.round(Math.max(W, H) / 120)));
    ctx.font = `bold ${fontSize}px Consolas, Menlo, "DejaVu Sans Mono", monospace`;
    ctx.textBaseline = 'top';
    cw = Math.max(5, Math.ceil(ctx.measureText('M').width));
    ch = Math.max(8, Math.ceil(fontSize * 1.25));

    COLS = Math.max(40, Math.floor(W / cw));
    ROWS = Math.max(24, Math.floor(H / ch));
    const N = COLS * ROWS;

    // Active 1600x936 photograph (rows 332..1268 of 1600x1600)
    const srcW = 1600;
    const srcH = 936;
    const gridAspect = (COLS * cw) / (ROWS * ch);
    const srcAspect = srcW / srcH;

    if (gridAspect < 1.05) {
      // Portrait mobile/tablet: fit full face width so both eyes, brows, and bindi are never cropped
      fitW = COLS;
      fitH = Math.max(1, Math.round((fitW * cw / srcAspect) / ch));
    } else if (srcAspect >= gridAspect) {
      // Landscape/desktop: cover-fit edge-to-edge
      fitH = ROWS;
      fitW = Math.max(COLS, Math.round((ROWS * ch * srcAspect) / cw));
    } else {
      fitW = COLS;
      fitH = Math.max(ROWS, Math.round((COLS * cw / srcAspect) / ch));
    }

    cropOx = Math.floor((fitW - COLS) / 2);
    cropOy = Math.floor((fitH - ROWS) / 2);

    // Draw cropped photo onto an offscreen COLS x ROWS canvas to sample exact cell RGBs
    const off = document.createElement('canvas');
    off.width = COLS;
    off.height = ROWS;
    const octx = off.getContext('2d');
    octx.fillStyle = '#000000';
    octx.fillRect(0, 0, COLS, ROWS);
    octx.drawImage(sourceImage, 0, 332, 1600, 936, -cropOx, -cropOy, fitW, fitH);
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

        const faceR2 = ((gx - 0.47) / 0.34) ** 2 + ((gy - 0.54) / 0.42) ** 2;
        const noseR2 = ((gx - 0.47) / 0.11) ** 2 + ((gy - 0.56) / 0.35) ** 2;
        DEPTH[idx] = 0.70 * Math.exp(-faceR2) + 0.30 * Math.exp(-noseR2);
      }
    }
  }

  function camera3d(t) {
    return {
      yaw: 0.028 * Math.sin(t * 0.36),
      pitch: 0.015 * Math.sin(t * 0.25 + 0.7),
      tilt: 0.016 * Math.sin(t * 0.36 + 0.4),
      zoom: 1.03 + 0.015 * Math.sin(t * 0.28)
    };
  }

  function look(t) {
    const cyc = t % 12.0;
    const leftGlance = -0.022 * smoother(1.6, 2.5, cyc) * (1.0 - smoother(4.0, 4.8, cyc));
    const rightGlance = 0.022 * smoother(5.4, 6.3, cyc) * (1.0 - smoother(8.0, 8.8, cyc));
    const upGlance = -0.010 * smoother(5.6, 6.4, cyc) * (1.0 - smoother(7.9, 8.7, cyc));
    return {
      lx: leftGlance + rightGlance + 0.004 * Math.sin(t * 0.45),
      ly: upGlance + 0.004 * Math.sin(t * 0.65 + 0.6)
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

  // ---- Audio engine (hoke_ruposh.mp3 with Web Audio ambient fallback) ---
  class AmbientAudio {
    constructor() {
      this.enabled = true;
      this.unlocked = false;
      this.ctx = null;
      this.master = null;
      this.useCustom = true;
      this.customAudio = new Audio(CUSTOM_MUSIC_PATH);
      this.customAudio.loop = true;
      this.customAudio.preload = 'auto';
      this.customAudio.volume = 0.7;
      this.customAudio.addEventListener('error', () => {
        this.useCustom = false;
        this.initFallbackSynth();
      });
    }

    initFallbackSynth() {
      if (this.ctx) return;
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      if (!AudioCtx) return;

      this.ctx = new AudioCtx();
      this.master = this.ctx.createGain();
      this.master.gain.value = 0.0001;

      const filter = this.ctx.createBiquadFilter();
      filter.type = 'lowpass';
      filter.frequency.value = 340;
      filter.Q.value = 1.2;

      const lfo = this.ctx.createOscillator();
      const lfoGain = this.ctx.createGain();
      lfo.frequency.value = 0.11;
      lfoGain.gain.value = 160;
      lfo.connect(lfoGain);
      lfoGain.connect(filter.frequency);
      lfo.start();

      const freqs = [73.42, 110.0, 146.83, 185.0, 220.0, 293.66];
      freqs.forEach((f, idx) => {
        const osc = this.ctx.createOscillator();
        const g = this.ctx.createGain();
        osc.type = idx < 2 ? 'triangle' : 'sine';
        osc.frequency.value = f;
        osc.detune.value = (idx % 2 === 0 ? 1 : -1) * (idx * 2.5);
        g.gain.value = idx < 2 ? 0.12 : 0.055;
        osc.connect(g);
        g.connect(filter);
        osc.start();
      });

      filter.connect(this.master);
      this.master.connect(this.ctx.destination);
    }

    updateUi() {
      // No visible HUD buttons
    }

    unlockFromGesture() {
      if (!this.enabled || this.unlocked) return;
      if (this.useCustom && this.customAudio) {
        const p = this.customAudio.play();
        if (p && typeof p.then === 'function') {
          p.then(() => {
            this.unlocked = true;
            if (!mainMusicStarted) {
              this.customAudio.pause();
              this.customAudio.currentTime = 0;
            }
            this.updateUi(false);
          }).catch(() => {});
        }
      } else {
        this.initFallbackSynth();
        if (this.ctx && this.ctx.state === 'suspended') {
          this.ctx.resume().then(() => {
            this.unlocked = true;
            this.updateUi(false);
          }).catch(() => {});
        }
      }
    }

    startMain() {
      if (!this.enabled) return;
      if (this.useCustom && this.customAudio) {
        this.customAudio.currentTime = 0;
        this.customAudio.muted = false;
        const p = this.customAudio.play();
        if (p && typeof p.then === 'function') {
          p.then(() => {
            this.unlocked = true;
          }).catch(() => {
            // Browser autoplay policy blocked unmuted audio until user gesture
          });
        }
      } else {
        this.initFallbackSynth();
        if (this.ctx && this.master) {
          const resumeAndFade = () => {
            const now = this.ctx.currentTime;
            this.master.gain.cancelScheduledValues(now);
            this.master.gain.setValueAtTime(Math.max(0.0001, this.master.gain.value), now);
            this.master.gain.exponentialRampToValueAtTime(0.45, now + 0.8);
            this.unlocked = true;
            this.updateUi(false);
          };
          if (this.ctx.state === 'suspended') {
            this.ctx.resume().then(resumeAndFade).catch(() => this.updateUi(true));
          } else {
            resumeAndFade();
          }
        }
      }
    }

    stopAndRewind() {
      if (this.useCustom && this.customAudio) {
        this.customAudio.pause();
        this.customAudio.currentTime = 0;
      } else if (this.ctx && this.master) {
        const now = this.ctx.currentTime;
        this.master.gain.cancelScheduledValues(now);
        this.master.gain.setValueAtTime(Math.max(0.0001, this.master.gain.value), now);
        this.master.gain.exponentialRampToValueAtTime(0.0001, now + 0.25);
      }
    }

    toggle() {
      this.enabled = !this.enabled;
      if (this.enabled) {
        if (mainMusicStarted) {
          if (this.useCustom && this.customAudio) {
            this.customAudio.play().then(() => {
              this.unlocked = true;
              this.updateUi(false);
            }).catch(() => this.updateUi(true));
          } else {
            this.initFallbackSynth();
            if (this.ctx && this.master) {
              if (this.ctx.state === 'suspended') this.ctx.resume();
              const now = this.ctx.currentTime;
              this.master.gain.cancelScheduledValues(now);
              this.master.gain.exponentialRampToValueAtTime(0.45, now + 0.6);
              this.unlocked = true;
              this.updateUi(false);
            }
          }
        } else {
          this.unlockFromGesture();
          this.updateUi(false);
        }
      } else {
        if (this.useCustom && this.customAudio) {
          this.customAudio.pause();
        } else if (this.ctx && this.master) {
          const now = this.ctx.currentTime;
          this.master.gain.cancelScheduledValues(now);
          this.master.gain.exponentialRampToValueAtTime(0.0001, now + 0.35);
        }
        this.updateUi(false);
      }
    }
  }

  const audio = new AmbientAudio();

  // ---- Frame rendering ----------------------------------------------------
  const buckets = new Map();

  function render(nowMs) {
    // Cap at ~35 FPS so mobile & 120Hz displays stay cool and responsive
    if (nowMs - lastRenderTime < 28) {
      requestAnimationFrame(render);
      return;
    }
    lastRenderTime = nowMs;

    const t = (nowMs - startTime) * 0.001;
    const N = COLS * ROWS;

    // Start the song right when the main face animation begins (after cloud intro)
    if (!mainMusicStarted && t >= CLOUD_END) {
      mainMusicStarted = true;
      audio.startMain();
    }

    // Cloud phase parameters
    const isCloudOnly = t <= CLOUD_END;
    const isTransition = t > CLOUD_END && t < TRANSITION_END;
    const expandP = isCloudOnly ? smoother(0, CLOUD_END, t) : 1;
    const maxR = 1.85;
    const cloudRadius = expandP * maxR;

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

    // Portrait 3D camera + gaze + blink parameters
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

        // 1. Cloud value (needed during intro and transition)
        let cloudLum = 0;
        let cr = 0;
        let cg = 0;
        let cb = 0;
        if (isCloudOnly || isTransition) {
          const d1 = Math.sin(fx * 3.1 - t * 0.85 + Math.cos(fy * 2.4 + t * 0.35));
          const d2 = Math.sin(fx * 5.7 - t * 1.35 + fy * 4.2 + 1.4) * 0.55;
          const d3 = Math.cos(fx * 9.3 - t * 1.9 - fy * 6.8) * 0.28;
          const raw = (d1 + d2 + d3) * 0.34 + 0.5;
          cloudLum = Math.pow(clamp01(raw), 1.15);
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
          outR = cr * mask + coreGlow * 0.85;
          outG = cg * mask + coreGlow * 0.78;
          outB = cb * mask + coreGlow * 0.70;
        } else {
          // 2. Portrait 3D parallax + UV-warped blinking
          const gx = GX[i];
          const gy = GY[i];
          const depth = DEPTH[i];

          const px = 0.48;
          const py = 0.52;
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
                const irho = Math.hypot(rx, ry);
                const eyeOpen =
                  xFeather *
                  ss(upperY, upperY + eye.hh * 0.25, ry) *
                  ss(lowerY, lowerY - eye.hh * 0.25, ry);
                const gazeW = ss(eye.irisR * 1.15, eye.irisR * 0.7, irho) * eyeOpen;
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

          const ix = Math.max(0, Math.min(COLS - 1, Math.round(wsx * fitW - cropOx - 0.5)));
          const iy = Math.max(0, Math.min(ROWS - 1, Math.round(wsy * fitH - cropOy - 0.5)));
          const sIdx = (iy * COLS + ix) * 3;
          const dark = 1 - lashDarken;
          const pr = baseRgb[sIdx] * dark;
          const pg = baseRgb[sIdx + 1] * dark;
          const pb = baseRgb[sIdx + 2] * dark;

          const pLumRaw = 0.299 * pr + 0.587 * pg + 0.114 * pb;
          const pLum = Math.pow(clamp01((pLumRaw - 0.03) / 0.88), 0.85);
          const pColR = clamp01(pr * 1.15);
          const pColG = clamp01(pg * 1.15);
          const pColB = clamp01(pb * 1.15);

          if (isTransition) {
            const parting = ss(threshold + 0.5, threshold - 0.5, frad - cloudLum * 0.35);
            const reveal = clamp01(parting * revealFade);
            outLum = cloudLum * (1 - reveal) + pLum * faceFade * reveal;
            outR = cr * (1 - reveal) + pColR * faceFade * reveal;
            outG = cg * (1 - reveal) + pColG * faceFade * reveal;
            outB = cb * (1 - reveal) + pColB * faceFade * reveal;
          } else {
            outLum = pLum;
            outR = pColR;
            outG = pColG;
            outB = pColB;
          }
        }

        // Subtle animated dither noise to smooth gradients
        const grain = (Math.random() - 0.5) * 0.052;
        outLum = clamp01(outLum + grain * ss(0, 0.25, outLum));

        const charIdx = Math.min(RAMP.length - 1, Math.floor(outLum * RAMP.length));
        const chChar = RAMP[charIdx];
        if (chChar === ' ') continue;

        const qr = (Math.floor(clamp01(outR) * 255) >> 4) << 4;
        const qg = (Math.floor(clamp01(outG) * 255) >> 4) << 4;
        const qb = (Math.floor(clamp01(outB) * 255) >> 4) << 4;
        if (qr === 0 && qg === 0 && qb === 0) continue;

        const colorKey = (qr << 16) | (qg << 8) | qb;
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

  // ---- Init ---------------------------------------------------------------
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

    // Keep listening for a user gesture until audio is unlocked by the browser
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
