
import math
import os
import sys
import time

print("art based on reference photo", flush=True)
os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"

import numpy as np
from PIL import Image
import pygame

FPS = 60
CLOUD_END = 2.2
TRANSITION_END = 4.2
NOISE_RNG = np.random.default_rng(42)
RECORD = "--record" in sys.argv
OUT_DIR = "frames"
if RECORD:
    os.makedirs(OUT_DIR, exist_ok=True)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ASSET_PATH = os.path.join(BASE_DIR, "assets", "reference.webp")
MUSIC_PATH = os.path.join(BASE_DIR, "hoke_ruposh.mp3")

pygame.init()
_has_music = False
try:
    pygame.mixer.init()
    if os.path.exists(MUSIC_PATH):
        pygame.mixer.music.load(MUSIC_PATH)
        pygame.mixer.music.set_volume(0.7)
        _has_music = True
except pygame.error:
    pass

_info = pygame.display.Info()
W = _info.current_w or 1280
H = _info.current_h or 720
FONT_SIZE = max(7, min(10, H // 110))

flags = 0 if RECORD else (pygame.FULLSCREEN | pygame.DOUBLEBUF)
screen = pygame.display.set_mode((W, H), flags)
pygame.display.set_caption("nayanika - eyes.py")
font = pygame.font.SysFont("consolas,menlo,dejavusansmono,liberationmono,couriernew", FONT_SIZE, bold=True)
cw, ch = font.size("M")
COLS, ROWS = W // cw, H // ch

RAMP = " .':-~=+*oxO0#%@"


def ss(a, b, x):
    denom = b - a
    with np.errstate(divide="ignore", invalid="ignore"):
        k = np.where(denom == 0, 0.0, (x - a) / denom)
    k = np.clip(k, 0.0, 1.0)
    return k * k * (3 - 2 * k)


def smoother(a, b, x):
    denom = b - a
    with np.errstate(divide="ignore", invalid="ignore"):
        k = np.where(denom == 0, 0.0, (x - a) / denom)
    k = np.clip(k, 0.0, 1.0)
    return k * k * k * (k * (k * 6.0 - 15.0) + 10.0)


def load_reference_grid():
    im = Image.open(ASSET_PATH).convert("RGB")
    src_w, src_h = im.size
    grid_aspect = (COLS * cw) / (ROWS * ch)
    src_aspect = src_w / src_h

    if grid_aspect < 1.05:
        fit_w = COLS
        fit_h = max(1, int(round((fit_w * cw / src_aspect) / ch)))
    else:
        fit_h = ROWS
        fit_w = max(1, int(round((fit_h * ch * src_aspect) / cw)))

    resized = im.resize((fit_w, fit_h), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (COLS, ROWS), (0, 0, 0))
    ox = (fit_w - COLS) // 2
    oy = (fit_h - ROWS) // 2
    canvas.paste(resized, (-ox, -oy))

    img_arr = np.asarray(canvas, dtype=np.float32) / 255.0
    return img_arr, (ox, oy, fit_w, fit_h)


BASE_RGB_GRID, (CROP_OX, CROP_OY, FIT_W, FIT_H) = load_reference_grid()

_gx = (np.arange(COLS) + 0.5 + CROP_OX) / FIT_W
_gy = (np.arange(ROWS) + 0.5 + CROP_OY) / FIT_H
GX, GY = np.meshgrid(_gx, _gy)

_fx = np.linspace(-1.0, 1.0, COLS)
_fy = np.linspace(-1.0, 1.0, ROWS)
FX, FY = np.meshgrid(_fx, _fy)
FRAD = np.hypot(FX * 1.1, FY)

_face_r2 = ((GX - 0.48) / 0.30) ** 2 + ((GY - 0.46) / 0.30) ** 2
_nose_r2 = ((GX - 0.50) / 0.10) ** 2 + ((GY - 0.46) / 0.18) ** 2
DEPTH = (0.70 * np.exp(-_face_r2) + 0.30 * np.exp(-_nose_r2)).astype(np.float32)

EYE_TILT = -0.251
COS_T = math.cos(EYE_TILT)
SIN_T = math.sin(EYE_TILT)

EYES = (
    {"cx": 0.333, "cy": 0.422, "hw": 0.088, "hh": 0.044, "iris_r": 0.036},
    {"cx": 0.629, "cy": 0.346, "hw": 0.082, "hh": 0.044, "iris_r": 0.036},
)


def sample_grid(nx, ny):
    ix = np.clip(np.rint(nx * FIT_W - CROP_OX - 0.5).astype(int), 0, COLS - 1)
    iy = np.clip(np.rint(ny * FIT_H - CROP_OY - 0.5).astype(int), 0, ROWS - 1)
    return BASE_RGB_GRID[iy, ix]


def cloud_field(t):
    d1 = np.sin(FX * 3.1 - t * 0.85 + np.cos(FY * 2.4 + t * 0.35))
    d2 = np.sin(FX * 5.7 - t * 1.35 + FY * 4.2 + 1.4) * 0.55
    d3 = np.cos(FX * 9.3 - t * 1.9 - FY * 6.8) * 0.28
    d4 = np.sin((FX + FY) * 13.0 - t * 2.4) * 0.14
    raw = (d1 + d2 + d3 + d4) * 0.32 + 0.50
    density = np.clip(raw, 0.0, 1.0) ** 1.15

    mist_dark = np.array([0.16, 0.15, 0.18], dtype=np.float32)
    mist_light = np.array([0.78, 0.74, 0.72], dtype=np.float32)
    col = mist_dark + density[..., None] * (mist_light - mist_dark)
    return density, col


def camera_3d(t):
    ease_in = smoother(0.0, 3.2, t)
    yaw = 0.024 * math.sin(t * 0.36)
    pitch = 0.014 * math.sin(t * 0.25 + 0.7)
    tilt = 0.014 * math.sin(t * 0.36 + 0.4)
    zoom = 1.04 + 0.16 * ease_in + 0.025 * math.sin(t * 0.28)
    return yaw, pitch, tilt, zoom


def look(t):
    cyc = t % 12.0
    left_glance = -0.011 * smoother(1.6, 2.7, cyc) * (1.0 - smoother(3.9, 4.9, cyc))
    right_glance = 0.011 * smoother(5.4, 6.5, cyc) * (1.0 - smoother(7.9, 8.9, cyc))
    up_glance = -0.004 * smoother(5.6, 6.6, cyc) * (1.0 - smoother(7.8, 8.8, cyc))
    raw_x = left_glance + right_glance + 0.002 * math.sin(t * 0.45)
    raw_y = up_glance + 0.0015 * math.sin(t * 0.65 + 0.6)
    return float(raw_x * COS_T - raw_y * SIN_T), float(raw_x * SIN_T + raw_y * COS_T)


def blink_amount(t):
    cyc = t % 12.0
    close = 0.0
    for at in (3.2, 8.6):
        down = smoother(at - 0.26, at, cyc)
        up = 1.0 - smoother(at + 0.08, at + 0.44, cyc)
        close = max(close, down * up)
    return float(np.clip(close, 0.0, 1.0))


def portrait_scene(anim_t):
    yaw, pitch, tilt, zoom = camera_3d(anim_t)
    ct, st = math.cos(tilt), math.sin(tilt)

    px, py = 0.48, 0.39
    dx_c = (GX - px) / zoom
    dy_c = (GY - py) / zoom
    persp = 1.0 + 0.06 * yaw * (GX - px)
    rx_cam = dx_c * ct - dy_c * st
    ry_cam = dx_c * st + dy_c * ct
    sx = px + rx_cam * persp - yaw * (DEPTH - 0.35)
    sy = py + ry_cam - pitch * (DEPTH - 0.35)

    close = blink_amount(anim_t)
    look_x, look_y = look(anim_t)

    wsx = sx.copy()
    wsy = sy.copy()
    lash_darken = np.zeros_like(sx)

    for eye in EYES:
        cx, cy, hw, hh, iris_r = eye["cx"], eye["cy"], eye["hw"], eye["hh"], eye["iris_r"]

        dx = sx - cx
        dy = sy - cy
        rx = dx * COS_T + dy * SIN_T
        ry = -dx * SIN_T + dy * COS_T

        lx = np.clip(rx / hw, -1.5, 1.5)
        arch = np.sqrt(np.clip(1.0 - lx ** 2, 0.0, 1.0))
        upper_y = -hh * 0.88 * arch
        lower_y = hh * 0.78 * arch
        x_feather = ss(1.02, 0.78, np.abs(lx))

        if abs(look_x) > 1e-4 or abs(look_y) > 1e-4:
            irho_norm = np.hypot(rx / iris_r, ry / (iris_r * 0.865))
            eye_open = x_feather * ss(upper_y, upper_y + hh * 0.28, ry) * ss(lower_y, lower_y - hh * 0.28, ry)
            gaze_w = smoother(1.25, 0.72, irho_norm) * eye_open
            wsx = wsx - look_x * gaze_w
            wsy = wsy - look_y * gaze_w

        if close > 0.005:
            lid_line = upper_y + close * 0.84 * (lower_y - upper_y)
            lower_line = lower_y - close * 0.16 * (lower_y - upper_y)

            top_anchor = upper_y - hh * 0.95
            span_dst = np.maximum(lid_line - top_anchor, 1e-4)
            span_src = np.maximum(upper_y - top_anchor, 1e-4)
            in_upper_lid = (ry > top_anchor) & (ry <= lid_line) & (x_feather > 0.01)

            t_lid = np.clip((ry - top_anchor) / span_dst, 0.0, 1.0)
            src_ry_upper = top_anchor + t_lid * span_src
            delta_ry_upper = (src_ry_upper - ry) * x_feather

            bot_anchor = lower_y + hh * 0.35
            span_bot_dst = np.maximum(bot_anchor - lid_line, 1e-4)
            span_bot_src = np.maximum(bot_anchor - lower_y, 1e-4)
            in_lower_lid = (ry > lid_line) & (ry < bot_anchor) & (x_feather > 0.01)

            t_bot = np.clip((bot_anchor - ry) / span_bot_dst, 0.0, 1.0)
            bot_pull = ss(lower_line - hh * 0.25, lower_y, ry) * close * 0.35
            src_ry_lower = bot_anchor - t_bot * span_bot_src
            delta_ry_lower = (src_ry_lower - ry) * x_feather * bot_pull

            delta_ry = np.where(in_upper_lid, delta_ry_upper, np.where(in_lower_lid, delta_ry_lower, 0.0))

            wsx = wsx - delta_ry * SIN_T
            wsy = wsy + delta_ry * COS_T

            crease = np.exp(-(((ry - lid_line) / (hh * 0.09)) ** 2)) * x_feather * ss(0.05, 0.35, close) * 0.65
            lash_darken = np.maximum(lash_darken, crease)

    col = sample_grid(wsx, wsy).copy()
    col = col * (1.0 - lash_darken[..., None])

    in_photo = (wsx >= 0.0) & (wsx <= 1.0) & (wsy >= 0.0) & (wsy <= 1.0)
    edge_fade = ss(0.0, 0.14, wsx) * ss(1.0, 0.86, wsx) * ss(0.0, 0.10, wsy) * ss(1.0, 0.90, wsy)
    lum = 0.299 * col[..., 0] + 0.587 * col[..., 1] + 0.114 * col[..., 2]
    lum = np.where(in_photo, (0.09 + 0.91 * (np.clip(lum / 0.48, 0.0, 1.0) ** 0.65)) * edge_fade, 0.0)
    mono = np.clip(0.18 + lum * 0.82, 0.0, 1.0)
    col = np.where(in_photo[..., None], np.repeat(mono[..., None], 3, axis=2), 0.0)
    return lum, col


def scene(t):
    cloud_lum, _ = cloud_field(t)

    if t <= CLOUD_END:
        expand_p = smoother(0.0, CLOUD_END, t)
        max_r = float(FRAD.max()) + 0.35
        radius = expand_p * max_r
        core_glow = np.exp(-((FRAD / max(0.03, 0.08 + expand_p * 0.25)) ** 2)) * (1.0 - expand_p) * 0.65
        mask = ss(radius + 0.28, radius - 0.18, FRAD - cloud_lum * 0.22)
        lum = np.clip(cloud_lum * mask + core_glow, 0.0, 1.0)
        mono = np.clip(0.18 + lum * 0.82, 0.0, 1.0)
        col = np.repeat(mono[..., None], 3, axis=2)
    else:
        anim_t = max(0.0, t - CLOUD_END)
        p_lum, _ = portrait_scene(anim_t)

        if t < TRANSITION_END:
            prog = ss(CLOUD_END, TRANSITION_END, t)
            threshold = -0.45 + prog * 2.65
            parting = ss(threshold + 0.50, threshold - 0.50, FRAD - cloud_lum * 0.35)
            reveal = np.clip(parting * ss(0.0, 0.35, prog), 0.0, 1.0)
            face_fade = ss(0.05, 0.75, prog)
            lum = cloud_lum * (1.0 - reveal) + (p_lum * face_fade) * reveal
        else:
            lum = p_lum
        mono = np.clip(0.18 + lum * 0.82, 0.0, 1.0)
        col = np.repeat(mono[..., None], 3, axis=2)

    grain = NOISE_RNG.uniform(-0.030, 0.030, size=lum.shape).astype(np.float32)
    lum = np.clip(lum + grain * ss(0.0, 0.18, lum), 0.0, 1.0)
    return lum.reshape(-1), col.reshape(-1, 3)


def draw(t):
    lum, col = scene(t)
    chars = np.array(list(RAMP))
    idx = np.minimum((np.clip(lum, 0, 1) * len(RAMP)).astype(int), len(RAMP) - 1)
    ch_arr = chars[idx]

    rgb = ((np.clip(col, 0, 1) * 255).astype(int) // 8) * 8

    screen.fill((0, 0, 0))
    blits = []
    n_cells = COLS * ROWS
    for j in range(n_cells):
        c = ch_arr[j]
        if c == " ":
            continue
        r, g, b_val = int(rgb[j, 0]), int(rgb[j, 1]), int(rgb[j, 2])
        if r == 0 and g == 0 and b_val == 0:
            continue
        key = (c, (r, g, b_val))
        surf = _glyphs.get(key)
        if surf is None:
            surf = _glyphs[key] = font.render(c, True, (r, g, b_val))
        blits.append((surf, (j % COLS * cw, j // COLS * ch)))
    screen.blits(blits, doreturn=False)


_glyphs = {}


def run(duration=None):
    pygame.display.set_caption("nayanika - eyes.py")
    if RECORD:
        total = int((duration or (TRANSITION_END + 12.0)) * FPS)
        for f in range(total):
            for e in pygame.event.get():
                if e.type == pygame.QUIT:
                    pygame.quit()
                    return
            draw(f / FPS)
            pygame.display.flip()
            pygame.image.save(screen, f"{OUT_DIR}/f_{f:04d}.png")
        print(f"saved {total} frames to {OUT_DIR}/")
        pygame.quit()
        return

    clock, start = pygame.time.Clock(), time.perf_counter()
    music_started = False
    while True:
        t = time.perf_counter() - start
        if _has_music and not music_started and t >= CLOUD_END:
            pygame.mixer.music.play(-1)
            music_started = True
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key in (pygame.K_ESCAPE, pygame.K_q)):
                pygame.quit()
                return
        draw(t)
        pygame.display.flip()
        clock.tick(FPS)


if __name__ == "__main__":
    run()
