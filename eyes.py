"""Two dark-brown eyes open beneath slanted brows, a red bindi glowing between
them. Opens full-screen with drifting ASCII clouds that part smoothly to reveal
the full-screen face with 3D-like camera parallax, surroundings-scanning gaze,
and UV-warped natural blinking."""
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

ASSET_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "reference.webp")
MUSIC_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hoke_ruposh.mp3")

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
FONT_SIZE = max(8, min(14, H // 88))

flags = 0 if RECORD else (pygame.FULLSCREEN | pygame.DOUBLEBUF)
screen = pygame.display.set_mode((W, H), flags)
pygame.display.set_caption("eyes.py")
font = pygame.font.SysFont("consolas,menlo,dejavusansmono,liberationmono,couriernew", FONT_SIZE, bold=True)
cw, ch = font.size("M")
COLS, ROWS = W // cw, H // ch

RAMP = " .:-~+*oxO#@"          # dark -> bright, used to pick a character from luminance


def ss(a, b, x):
    """Smooth 0 to 1 as x goes from a to b."""
    denom = b - a
    with np.errstate(divide="ignore", invalid="ignore"):
        k = np.where(denom == 0, 0.0, (x - a) / denom)
    k = np.clip(k, 0.0, 1.0)
    return k * k * (3 - 2 * k)


def smoother(a, b, x):
    """5th-order smootherstep (zero 1st & 2nd derivatives at endpoints) for silky blinking."""
    denom = b - a
    with np.errstate(divide="ignore", invalid="ignore"):
        k = np.where(denom == 0, 0.0, (x - a) / denom)
    k = np.clip(k, 0.0, 1.0)
    return k * k * k * (k * (k * 6.0 - 15.0) + 10.0)


def load_reference_grid():
    """Load assets/reference.webp, crop out its black letterbox bars (rows 332..1268),
    and cover-fit the face across the entire full-screen ASCII grid (COLS x ROWS)."""
    im = Image.open(ASSET_PATH).convert("RGB")
    # Crop active 1600x936 photograph so the face fills the entire screen
    im = im.crop((0, 332, 1600, 1268))
    src_w, src_h = im.size

    grid_aspect = (COLS * cw) / (ROWS * ch)
    src_aspect = src_w / src_h

    # Cover-fit: fill 100% of COLS x ROWS with zero black bars
    if src_aspect >= grid_aspect:
        fit_h = ROWS
        fit_w = max(COLS, int(round((ROWS * ch * src_aspect) / cw)))
    else:
        fit_w = COLS
        fit_h = max(ROWS, int(round((COLS * cw / src_aspect) / ch)))

    resized = im.resize((fit_w, fit_h), Image.Resampling.LANCZOS)
    ox = (fit_w - COLS) // 2
    oy = (fit_h - ROWS) // 2
    cropped = resized.crop((ox, oy, ox + COLS, oy + ROWS))

    img_arr = np.asarray(cropped, dtype=np.float32) / 255.0
    return img_arr, (ox, oy, fit_w, fit_h)


BASE_RGB_GRID, (CROP_OX, CROP_OY, FIT_W, FIT_H) = load_reference_grid()

# Cell coordinates in normalized 1600x936 cropped-photo space [0..1]
_gx = (np.arange(COLS) + 0.5 + CROP_OX) / FIT_W
_gy = (np.arange(ROWS) + 0.5 + CROP_OY) / FIT_H
GX, GY = np.meshgrid(_gx, _gy)  # shape (ROWS, COLS)

# Full-screen normalized coordinates [-1..1] for cloud field
_fx = np.linspace(-1.0, 1.0, COLS)
_fy = np.linspace(-1.0, 1.0, ROWS)
FX, FY = np.meshgrid(_fx, _fy)
FRAD = np.hypot(FX * 1.1, FY)

# 2.5D facial depth field for 3D camera parallax (nose bridge & brows closest, edges furthest)
_face_r2 = ((GX - 0.47) / 0.34) ** 2 + ((GY - 0.54) / 0.42) ** 2
_nose_r2 = ((GX - 0.47) / 0.11) ** 2 + ((GY - 0.56) / 0.35) ** 2
DEPTH = (0.70 * np.exp(-_face_r2) + 0.30 * np.exp(-_nose_r2)).astype(np.float32)

# Exact eye landmarks on the cropped 1600x936 photo (tilted ~ -4.2 deg)
EYE_TILT = -0.074
COS_T = math.cos(EYE_TILT)
SIN_T = math.sin(EYE_TILT)

EYES = (
    {"cx": 0.249, "cy": 0.568, "hw": 0.118, "hh": 0.088, "iris_r": 0.052},
    {"cx": 0.693, "cy": 0.512, "hw": 0.128, "hh": 0.098, "iris_r": 0.058},
)


def sample_grid(nx, ny):
    """Nearest cell lookup in BASE_RGB_GRID from normalized cropped-photo coords."""
    ix = np.clip(np.rint(nx * FIT_W - CROP_OX - 0.5).astype(int), 0, COLS - 1)
    iy = np.clip(np.rint(ny * FIT_H - CROP_OY - 0.5).astype(int), 0, ROWS - 1)
    return BASE_RGB_GRID[iy, ix]


def cloud_field(t):
    """Full-screen billowing ASCII cloud density & warm-silver color."""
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
    """Smooth 3D camera orbit (yaw, pitch, subtle tilt & breathing zoom) around fixed face."""
    yaw = 0.028 * math.sin(t * 0.36)
    pitch = 0.015 * math.sin(t * 0.25 + 0.7)
    tilt = 0.016 * math.sin(t * 0.36 + 0.4)
    zoom = 1.03 + 0.015 * math.sin(t * 0.28)
    return yaw, pitch, tilt, zoom


def look(t):
    """Smooth, expressive gaze shifts so she appears to look around her surroundings."""
    cyc = t % 12.0
    left_glance = -0.022 * smoother(1.6, 2.5, cyc) * (1.0 - smoother(4.0, 4.8, cyc))
    right_glance = 0.022 * smoother(5.4, 6.3, cyc) * (1.0 - smoother(8.0, 8.8, cyc))
    up_glance = -0.010 * smoother(5.6, 6.4, cyc) * (1.0 - smoother(7.9, 8.7, cyc))
    lx = left_glance + right_glance + 0.004 * math.sin(t * 0.45)
    ly = up_glance + 0.004 * math.sin(t * 0.65 + 0.6)
    return float(lx), float(ly)


def blink_amount(t):
    """Reduced frequency (2 calm blinks per 12s) with 5th-order smootherstep easing."""
    cyc = t % 12.0
    close = 0.0
    for at in (3.2, 8.6):
        down = smoother(at - 0.26, at, cyc)
        up = 1.0 - smoother(at + 0.08, at + 0.44, cyc)
        close = max(close, down * up)
    return float(np.clip(close, 0.0, 1.0))


def portrait_scene(anim_t):
    """Render the full-screen fixed face with 3D depth-parallax camera angle,
    surroundings gaze, and UV-warped upper-eyelid blinking."""
    yaw, pitch, tilt, zoom = camera_3d(anim_t)
    ct, st = math.cos(tilt), math.sin(tilt)

    px, py = 0.48, 0.52
    dx_c = (GX - px) / zoom
    dy_c = (GY - py) / zoom
    persp = 1.0 + 0.06 * yaw * (GX - px)
    rx_cam = dx_c * ct - dy_c * st
    ry_cam = dx_c * st + dy_c * ct
    sx = px + rx_cam * persp - yaw * (DEPTH - 0.35)
    sy = py + ry_cam - pitch * (DEPTH - 0.35)

    close = blink_amount(anim_t)
    look_x, look_y = look(anim_t)

    # Apply UV-warped blinking & gaze in photo space before sampling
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

        # 1. Gaze shift on iris inside the eye opening
        if abs(look_x) > 1e-4 or abs(look_y) > 1e-4:
            irho = np.hypot(rx, ry)
            eye_open = x_feather * ss(upper_y, upper_y + hh * 0.25, ry) * ss(lower_y, lower_y - hh * 0.25, ry)
            gaze_w = ss(iris_r * 1.15, iris_r * 0.70, irho) * eye_open
            wsx = wsx - look_x * gaze_w
            wsy = wsy - look_y * gaze_w

        # 2. UV-warped natural blink: pull real upper-eyelid skin down to meet rising lower lid
        if close > 0.005:
            lid_line = upper_y + close * 0.84 * (lower_y - upper_y)
            lower_line = lower_y - close * 0.16 * (lower_y - upper_y)

            # Upper-lid stretch region: [upper_y - hh * 0.9, lid_line] -> samples [upper_y - hh * 0.9, upper_y]
            top_anchor = upper_y - hh * 0.95
            span_dst = np.maximum(lid_line - top_anchor, 1e-4)
            span_src = np.maximum(upper_y - top_anchor, 1e-4)
            in_upper_lid = (ry > top_anchor) & (ry <= lid_line) & (x_feather > 0.01)

            t_lid = np.clip((ry - top_anchor) / span_dst, 0.0, 1.0)
            src_ry_upper = top_anchor + t_lid * span_src
            delta_ry_upper = (src_ry_upper - ry) * x_feather

            # Lower-lid gentle rise region: [lid_line, lower_y + hh * 0.35]
            bot_anchor = lower_y + hh * 0.35
            span_bot_dst = np.maximum(bot_anchor - lid_line, 1e-4)
            span_bot_src = np.maximum(bot_anchor - lower_y, 1e-4)
            in_lower_lid = (ry > lid_line) & (ry < bot_anchor) & (x_feather > 0.01)

            t_bot = np.clip((bot_anchor - ry) / span_bot_dst, 0.0, 1.0)
            # Only compress/pull lower lid strongly once close > 0.5 or near lower_line
            bot_pull = ss(lower_line - hh * 0.25, lower_y, ry) * close * 0.35
            src_ry_lower = bot_anchor - t_bot * span_bot_src
            delta_ry_lower = (src_ry_lower - ry) * x_feather * bot_pull

            delta_ry = np.where(in_upper_lid, delta_ry_upper, np.where(in_lower_lid, delta_ry_lower, 0.0))

            # Rotate delta_ry back from eye-local space into photo (wsx, wsy) space
            wsx = wsx - delta_ry * SIN_T
            wsy = wsy + delta_ry * COS_T

            # Crisp, thin curved lash crease along lid_line
            crease = np.exp(-(((ry - lid_line) / (hh * 0.09)) ** 2)) * x_feather * ss(0.05, 0.35, close) * 0.65
            lash_darken = np.maximum(lash_darken, crease)

    col = sample_grid(wsx, wsy).copy()
    col = col * (1.0 - lash_darken[..., None])

    lum = 0.299 * col[..., 0] + 0.587 * col[..., 1] + 0.114 * col[..., 2]
    lum = np.clip((lum - 0.03) / 0.88, 0.0, 1.0) ** 0.85
    col = np.clip(col * 1.15, 0.0, 1.0)
    return lum, col


def scene(t):
    cloud_lum, cloud_col = cloud_field(t)

    if t <= CLOUD_END:
        # Start from a single point at center and expand smoothly to cover full screen
        expand_p = smoother(0.0, CLOUD_END, t)
        max_r = float(FRAD.max()) + 0.35
        radius = expand_p * max_r
        core_glow = np.exp(-((FRAD / max(0.03, 0.08 + expand_p * 0.25)) ** 2)) * (1.0 - expand_p) * 0.65
        mask = ss(radius + 0.28, radius - 0.18, FRAD - cloud_lum * 0.22)
        lum = np.clip(cloud_lum * mask + core_glow, 0.0, 1.0)
        col = cloud_col * mask[..., None] + core_glow[..., None] * np.array([0.85, 0.78, 0.70], dtype=np.float32)
    else:
        anim_t = max(0.0, t - CLOUD_END)
        p_lum, p_col = portrait_scene(anim_t)

        if t < TRANSITION_END:
            prog = ss(CLOUD_END, TRANSITION_END, t)
            threshold = -0.45 + prog * 2.65
            parting = ss(threshold + 0.50, threshold - 0.50, FRAD - cloud_lum * 0.35)
            reveal = np.clip(parting * ss(0.0, 0.35, prog), 0.0, 1.0)
            face_fade = ss(0.05, 0.75, prog)
            lum = cloud_lum * (1.0 - reveal) + (p_lum * face_fade) * reveal
            col = cloud_col * (1.0 - reveal[..., None]) + (p_col * face_fade) * reveal[..., None]
        else:
            lum, col = p_lum, p_col

    # Subtle animated ASCII dither noise to smooth character gradients & add film texture
    grain = NOISE_RNG.uniform(-0.026, 0.026, size=lum.shape).astype(np.float32)
    lum = np.clip(lum + grain * ss(0.0, 0.25, lum), 0.0, 1.0)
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
    pygame.display.set_caption("eyes.py")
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
