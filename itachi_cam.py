import os
import time
import math
import random
from collections import deque

import cv2
import numpy as np
import mediapipe as mp
import pyvirtualcam

try:
    from PIL import Image, ImageSequence
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False

ASSETS_DIR = "itachi_assets"
OVERWRITE_ASSETS = False

W, H = 640, 480

# ---------------- Einstellungen ----------------
CALIBRATE_SECONDS = 4.0      # Beim Start: so lange aus dem Bild gehen (Hintergrund wird aufgenommen)
LEARN_RATE = 0.20            # Hintergrund lernt laufend nach (nur dort, wo du nicht bist)
EYES_DURATION = 1.0          # Mangekyō leuchtet, Mund wird dunkel
DISSOLVE_DELAY = 0.35        # Mund-Krähe fliegt raus, dann beginnt die Auflösung
DISSOLVE_DURATION = 2.2      # So lange dauert das Auflösen des Körpers
DISSOLVE_SOFTNESS = 0.10
DISSOLVE_MODE = "outside_in"  # "outside_in" (von außen nach innen), "bottom_up", "top_down", "center_out"
GRADIENT_WEIGHT = 0.6
TOTAL_CROWS = 80             # Gesamtzahl Raben (bei Rucklern kleiner machen)
TOTAL_FEATHERS = 25
MAX_SPAWN_PER_FRAME = 10
SCENE_DARKEN = 0.14
REFORM_DURATION = 2.0        # Dauer beim Zurückkehren (Taste R)

MS_FILE = "mangekyo_sharingan_v2.png"
CROW_PREFIX = "crowv3_"
CROW_FRAMES = 14
CS = 192   # Sprite-Größe
SS = 3     # Supersampling für glatte Kanten

EYE_LEFT = [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7]
EYE_RIGHT = [362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382]


# ---------------------------------------------------------
# 1. ASSETS
# ---------------------------------------------------------
def generate_mangekyo(path):
    size = 192
    c = size // 2
    img = np.zeros((size, size, 4), dtype=np.uint8)
    img[:, :, 0] = 20
    img[:, :, 1] = 20
    img[:, :, 2] = 255
    glow = np.zeros((size, size), dtype=np.float32)
    cv2.circle(glow, (c, c), 66, 1.0, -1)
    glow = cv2.GaussianBlur(glow, (0, 0), 11) * 0.8
    img[:, :, 3] = (glow * 255).astype(np.uint8)

    cv2.circle(img, (c, c), 62, (25, 20, 215, 255), -1, cv2.LINE_AA)
    cv2.circle(img, (c, c), 62, (8, 8, 12, 255), 3, cv2.LINE_AA)
    for i in range(3):
        base_angle = i * 120.0 - 90.0
        pts = []
        for step in range(16):
            t = step / 15.0
            ang = math.radians(base_angle + t * 72.0)
            r = 14.0 + t * 40.0
            pts.append([c + r * math.cos(ang), c + r * math.sin(ang)])
        for step in range(16, -1, -1):
            t = step / 16.0
            ang = math.radians(base_angle + t * 78.0 + 6.0 * (1.0 - t))
            r = 20.0 + t * 30.0
            pts.append([c + r * math.cos(ang), c + r * math.sin(ang)])
        cv2.fillPoly(img, [np.array(pts, dtype=np.int32)], (8, 8, 12, 255), lineType=cv2.LINE_AA)
    cv2.circle(img, (c, c), 11, (8, 8, 12, 255), -1, cv2.LINE_AA)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    cv2.imwrite(path, img)


# ---- Rabe: Seitenansicht, gegliederter Flügel (Arm + Hand + Schwungfedern) ----
def _p(pt):
    return int(round(pt[0] * SS)), int(round(pt[1] * SS))


def _poly(img, pts, color):
    arr = np.array([_p(p) for p in pts], dtype=np.int32)
    cv2.fillPoly(img, [arr], color, lineType=cv2.LINE_AA)


def _feather(img, base, ang_deg, length, width, color):
    a = math.radians(ang_deg)
    dx, dy = math.cos(a), math.sin(a)
    px, py = -dy, dx
    bx, by = base
    tip = (bx + dx * length, by + dy * length)
    mid = (bx + dx * length * 0.55, by + dy * length * 0.55)
    _poly(img, [
        (bx + px * width * 0.5, by + py * width * 0.5),
        (mid[0] + px * width * 0.55, mid[1] + py * width * 0.55),
        tip,
        (mid[0] - px * width * 0.45, mid[1] - py * width * 0.45),
        (bx - px * width * 0.5, by - py * width * 0.5),
    ], color)


def _wing(img, shoulder, phase, col, scale=1.0):
    s1 = (1 - math.cos(phase)) / 2            # 0 = oben, 1 = unten
    s2 = (1 - math.cos(phase - 0.9)) / 2      # Handflügel hinkt hinterher (Peitscheneffekt)
    a1 = -105 + 160 * s1
    a2 = -125 + 200 * s2
    lf = (0.72 + 0.28 * abs(math.cos(phase))) * scale   # Verkürzung in Seitenansicht
    L1 = 38 * lf
    sx, sy = shoulder
    r1 = math.radians(a1)
    wx, wy = sx + L1 * math.cos(r1), sy + L1 * math.sin(r1)
    tr = 180 + 0.3 * a1
    for i in range(5):  # Armschwingen
        f = 0.12 + i * 0.2
        bx, by = sx + (wx - sx) * f, sy + (wy - sy) * f
        _feather(img, (bx, by), tr + (f - 0.5) * 16, (30 - 5 * f) * lf, 8.5, col)
    _feather(img, (sx, sy), a1, L1 + 10 * lf, 19 * scale, col)
    for i in range(8):  # Handschwingen (gefächert, spitz wie im Anime)
        ang = a2 + (i - 3.5) * 8.0 + 10
        length = (56 - abs(i - 3.5) * 3.0) * lf
        _feather(img, (wx, wy), ang, length, 7, col)


def _rim_light(img):
    """Bläulicher Lichtsaum an den Oberkanten (typischer Anime-Look)."""
    a = img[:, :, 3].astype(np.int16)
    dy = max(2, int(SS * 1.6))
    sh = np.zeros_like(a)
    sh[dy:] = a[:-dy]
    edge = np.clip(a - sh, 0, 255).astype(np.float32) / 255.0
    edge = cv2.GaussianBlur(edge, (0, 0), SS * 0.5)[:, :, None] * 0.85
    rim = np.array([175, 120, 90], np.float32)
    img[:, :, :3] = (img[:, :, :3] * (1 - edge) + rim * edge).astype(np.uint8)


def render_crow_frame(phase):
    S = CS * SS
    img = np.zeros((S, S, 4), dtype=np.uint8)
    bob = -2.0 * math.cos(phase)
    col_far = (56, 44, 38, 235)
    col_near = (24, 18, 16, 255)
    col_body = (28, 21, 18, 255)

    _wing(img, (84, 94 + bob), phase + 0.6, col_far, 0.92)

    tilt = 6 * math.sin(phase)
    for i in range(5):
        _feather(img, (64, 106 + bob), 180 + tilt + (i - 2) * 6.5, 36, 9, col_body)

    cv2.ellipse(img, _p((88, 104 + bob)), (32 * SS, 13 * SS), -6, 0, 360, col_body, -1, cv2.LINE_AA)
    cv2.circle(img, _p((118, 96 + bob)), 10 * SS, col_body, -1, cv2.LINE_AA)
    _poly(img, [(125, 91 + bob), (148, 97 + bob), (145, 99.5 + bob), (127, 103 + bob)], (44, 40, 40, 255))
    _poly(img, [(127, 100 + bob), (143, 100 + bob), (126, 104.5 + bob)], (36, 32, 32, 255))
    cv2.circle(img, _p((122, 94 + bob)), int(1.8 * SS), (150, 130, 160, 255), -1, cv2.LINE_AA)

    _wing(img, (92, 97 + bob), phase, col_near, 1.0)
    _rim_light(img)
    return cv2.resize(img, (CS, CS), interpolation=cv2.INTER_AREA)


def generate_assets(overwrite=False):
    os.makedirs(ASSETS_DIR, exist_ok=True)
    ms_path = os.path.join(ASSETS_DIR, MS_FILE)
    if overwrite or not os.path.exists(ms_path):
        generate_mangekyo(ms_path)
    for i in range(CROW_FRAMES):
        path = os.path.join(ASSETS_DIR, f"{CROW_PREFIX}{i:02d}.png")
        if overwrite or not os.path.exists(path):
            cv2.imwrite(path, render_crow_frame(2 * math.pi * i / CROW_FRAMES))


def load_crow_sprites():
    gif_path = os.path.join(ASSETS_DIR, "crow_anim.gif")
    if PIL_AVAILABLE and os.path.exists(gif_path):
        frames = []
        with Image.open(gif_path) as im:
            for frame in ImageSequence.Iterator(im):
                arr = np.array(frame.convert("RGBA"), dtype=np.uint8)
                frames.append(cv2.cvtColor(arr, cv2.COLOR_RGBA2BGRA))
        if frames:
            print(f"Lade eigenes GIF ({len(frames)} Frames): {gif_path}")
            return frames
    names = sorted(f for f in os.listdir(ASSETS_DIR) if f.startswith(CROW_PREFIX) and f.endswith(".png"))
    sprites = []
    for n in names:
        img = cv2.imread(os.path.join(ASSETS_DIR, n), cv2.IMREAD_UNCHANGED)
        if img is not None and img.shape[2] == 4:
            sprites.append(img)
    return sprites


def make_feather_sprite():
    s = 64
    img = np.zeros((s, s, 4), dtype=np.uint8)
    pts = np.array([[10, 54], [22, 40], [38, 22], [54, 10], [40, 30], [28, 46]], np.int32)
    cv2.fillPoly(img, [pts], (26, 20, 18, 240), lineType=cv2.LINE_AA)
    cv2.line(img, (10, 54), (54, 10), (62, 50, 42, 255), 1, cv2.LINE_AA)
    return img


# ---------------------------------------------------------
# 2. OVERLAY, RABEN, FEDERN
# ---------------------------------------------------------
def overlay_png(bg, fg, x, y, scale=1.0, angle=0.0, alpha_mult=1.0):
    if fg is None or alpha_mult <= 0.0:
        return
    sprite = fg
    if scale != 1.0:
        nw = max(1, int(sprite.shape[1] * scale))
        nh = max(1, int(sprite.shape[0] * scale))
        sprite = cv2.resize(sprite, (nw, nh), interpolation=cv2.INTER_AREA)
    if abs(angle) > 2.0:
        h, w = sprite.shape[:2]
        M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
        sprite = cv2.warpAffine(sprite, M, (w, h), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT)

    h, w = sprite.shape[:2]
    x1, y1 = int(x - w // 2), int(y - h // 2)
    x2, y2 = x1 + w, y1 + h
    bg_h, bg_w = bg.shape[:2]
    if x1 >= bg_w or y1 >= bg_h or x2 <= 0 or y2 <= 0:
        return
    fx1, fy1 = max(0, -x1), max(0, -y1)
    fx2, fy2 = w - max(0, x2 - bg_w), h - max(0, y2 - bg_h)
    bx1, by1 = max(0, x1), max(0, y1)
    bx2, by2 = bx1 + (fx2 - fx1), by1 + (fy2 - fy1)

    sp = sprite[fy1:fy2, fx1:fx2]
    roi = bg[by1:by2, bx1:bx2]
    a = sp[:, :, 3:4].astype(np.float32) * (alpha_mult / 255.0)
    r = roi.astype(np.float32)
    r += a * (sp[:, :, :3].astype(np.float32) - r)
    roi[:] = r


_SCALE_CACHE = {}


def get_sprite(frames, idx, flip, scale):
    q = max(2, int(round(scale * 20)))
    key = (id(frames), idx, flip, q)
    sp = _SCALE_CACHE.get(key)
    if sp is None:
        base = cv2.flip(frames[idx], 1) if flip else frames[idx]
        nw = max(1, int(base.shape[1] * q / 20))
        nh = max(1, int(base.shape[0] * q / 20))
        sp = cv2.resize(base, (nw, nh), interpolation=cv2.INTER_AREA)
        _SCALE_CACHE[key] = sp
    return sp


def ease_out(t):
    t = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - t) ** 3


def smoothstep(t):
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


class CrowParticle:
    """Schwarm-Rabe: entsteht an der Auflösungskante, beschleunigt, steigt in Kurven auf."""

    def __init__(self, x, y, frames, center, size_factor):
        self.x, self.y = float(x), float(y)
        self.frames = frames
        self.n = len(frames)
        right = (x >= center[0]) if random.random() < 0.75 else (x < center[0])
        self.side = 1 if right else -1
        self.off = random.uniform(-1.1, 0.25)       # Flugwinkel (negativ = aufwärts)
        self.max_speed = random.uniform(5.5, 10.0)
        self.frame_pos = random.uniform(0, self.n)
        self.anim_speed = random.uniform(0.75, 1.05)
        self.base_scale = random.uniform(0.26, 0.55) * size_factor
        toward = random.random() < 0.22              # fliegt auf die Kamera zu
        self.grow = random.uniform(0.012, 0.03) if toward else random.uniform(-0.002, 0.004)
        self.life = random.randint(60, 100)
        self.age = 0

    def update_and_draw(self, canvas):
        self.age += 1
        self.off += random.uniform(-0.035, 0.025) - 0.003
        self.off = max(-1.25, min(0.45, self.off))
        speed = min(self.max_speed, 2.2 + 0.30 * self.age)
        h = self.off if self.side > 0 else math.pi - self.off
        vx, vy = math.cos(h) * speed, math.sin(h) * speed

        self.frame_pos = (self.frame_pos + self.anim_speed) % self.n
        wing_phase = 2 * math.pi * self.frame_pos / self.n
        self.x += vx
        self.y += vy - math.sin(wing_phase) * 1.4    # Körper steigt beim Abwärtsschlag

        tilt = math.degrees(math.atan2(-vy, max(1.0, abs(vx)))) * 0.55
        angle = tilt if self.side > 0 else -tilt
        scale = self.base_scale * (0.4 + 0.6 * ease_out(self.age / 10.0)) * (1.0 + self.grow * self.age)
        scale = max(0.1, min(1.6, scale))
        alpha = min(1.0, self.age / 5.0) * min(1.0, self.life / 18.0)
        sprite = get_sprite(self.frames, int(self.frame_pos), self.side < 0, scale)
        overlay_png(canvas, sprite, self.x, self.y, angle=angle, alpha_mult=alpha)

        self.life -= 1
        return self.life > 0


class ConvergingCrow:
    """Beim Zurückkehren (R): Raben fliegen von außen in den Körper hinein und verschwinden."""

    def __init__(self, tx, ty, frames, center, size_factor):
        ang = math.atan2(ty - center[1], tx - center[0]) + random.uniform(-0.8, 0.8)
        dist = random.uniform(170, 320)
        self.tx, self.ty = float(tx), float(ty)
        self.sx = self.tx + math.cos(ang) * dist
        self.sy = self.ty + math.sin(ang) * dist - random.uniform(0, 60)
        self.frames = frames
        self.n = len(frames)
        self.frame_pos = random.uniform(0, self.n)
        self.anim_speed = random.uniform(0.8, 1.05)
        self.life = random.randint(16, 26)
        self.age = 0
        self.base_scale = random.uniform(0.26, 0.5) * size_factor
        self.side = 1 if self.tx >= self.sx else -1

    def update_and_draw(self, canvas):
        self.age += 1
        u = min(1.0, self.age / self.life)
        e = u ** 1.6
        wob = math.sin(self.age * 0.5) * 3.0
        x = self.sx + (self.tx - self.sx) * e
        y = self.sy + (self.ty - self.sy) * e + wob
        self.frame_pos = (self.frame_pos + self.anim_speed) % self.n
        dx, dy = self.tx - self.sx, self.ty - self.sy
        tilt = math.degrees(math.atan2(-dy, max(1.0, abs(dx)))) * 0.5
        angle = tilt if self.side > 0 else -tilt
        scale = self.base_scale * (1.0 - 0.5 * max(0.0, (u - 0.8) / 0.2))
        alpha = min(1.0, self.age / 4.0) * min(1.0, (self.life - self.age) / 5.0)
        sprite = get_sprite(self.frames, int(self.frame_pos), self.side < 0, max(0.1, scale))
        overlay_png(canvas, sprite, x, y, angle=angle, alpha_mult=alpha)
        return self.age < self.life


class BigCrow:
    """Die große Krähe, die aus dem Mund kommt und auf die Kamera zufliegt."""

    def __init__(self, x, y, frames):
        self.x, self.y = float(x), float(y)
        self.frames = frames
        self.n = len(frames)
        self.side = random.choice([-1, 1])
        self.age = 0
        self.life = 75
        self.frame_pos = 0.0

    def update_and_draw(self, canvas):
        t = self.age
        self.age += 1
        self.frame_pos = (self.frame_pos + 1.05) % self.n
        wing_phase = 2 * math.pi * self.frame_pos / self.n
        self.x += self.side * (1.2 + 0.16 * t)
        self.y += -(0.8 + 0.12 * t) - math.sin(wing_phase) * 1.8
        scale = 0.16 + 1.30 * ease_out(t / 18.0) + 0.010 * max(0, t - 18)
        alpha = min(1.0, t / 3.0) * min(1.0, (self.life - t) / 10.0)
        tilt = 18.0 * min(1.0, t / 25.0)
        angle = tilt if self.side > 0 else -tilt
        sprite = get_sprite(self.frames, int(self.frame_pos), self.side < 0, min(scale, 1.7))
        overlay_png(canvas, sprite, self.x, self.y, angle=angle, alpha_mult=alpha)
        return self.age < self.life


class Feather:
    def __init__(self, x, y, sprite):
        self.x, self.y = float(x), float(y)
        self.sprite = sprite
        self.vx = random.uniform(-2.5, 2.5)
        self.vy = random.uniform(-3.5, -0.5)
        self.rot = random.uniform(0, 360)
        self.rot_v = random.uniform(-9, 9)
        self.scale = random.uniform(0.35, 0.7)
        self.t = random.uniform(0, math.tau)
        self.life = random.randint(35, 70)

    def update_and_draw(self, canvas):
        self.t += 0.2
        self.vy += 0.12
        self.vx *= 0.97
        self.x += self.vx + math.sin(self.t) * 1.2
        self.y += self.vy
        self.rot += self.rot_v
        overlay_png(canvas, self.sprite, self.x, self.y, scale=self.scale,
                    angle=self.rot, alpha_mult=min(1.0, self.life / 15.0))
        self.life -= 1
        return self.life > 0


# ---------------------------------------------------------
# 3. MASKE, AUFLÖSUNG, AUGEN, MUND
# ---------------------------------------------------------
def build_solid_mask(segmentation_mask, threshold=0.28, k=15):
    raw = (segmentation_mask > threshold).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    dil = cv2.dilate(raw, kernel, iterations=1)
    k2 = k | 1
    return np.clip(cv2.GaussianBlur(dil.astype(np.float32), (k2, k2), 0), 0.0, 1.0)


def build_dissolve_map(mask2d, mode):
    ys, xs = np.where(mask2d > 0.5)
    if len(xs) < 50:
        xs, ys = np.array([0, W - 1]), np.array([0, H - 1])
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    cx, cy = float(xs.mean()), float(ys.mean())
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    person = mask2d > 0.5
    if mode == "outside_in":
        dt = cv2.distanceTransform(person.astype(np.uint8), cv2.DIST_L2, 5)
        ref = float(np.percentile(dt[person], 98)) if person.any() else 1.0
        grad = dt / max(1.0, ref)          # Rand = 0 (zuerst weg), Körpermitte = 1 (zuletzt)
    elif mode == "top_down":
        grad = (yy - y0) / max(1.0, float(y1 - y0))
    elif mode == "center_out":
        dist = np.hypot(xx - cx, yy - cy)
        dmax = dist[person].max() if person.any() else dist.max()
        grad = dist / max(1.0, float(dmax))
    else:
        grad = (y1 - yy) / max(1.0, float(y1 - y0))
    grad = np.clip(grad, 0.0, 1.0)

    def noise(h, w):
        return cv2.resize(np.random.rand(h, w).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)

    nz = 0.35 * noise(3, 4) + 0.35 * noise(8, 10) + 0.20 * noise(24, 32) + 0.10 * noise(60, 80)
    nz = (nz - nz.min()) / max(1e-6, float(nz.max() - nz.min()))
    t = GRADIENT_WEIGHT * grad + (1.0 - GRADIENT_WEIGHT) * nz
    if person.sum() > 50:
        lo, hi = np.percentile(t[person], [1, 99])
    else:
        lo, hi = float(t.min()), float(t.max())
    t = np.clip((t - lo) / max(1e-6, hi - lo), 0.0, 1.0)
    size_factor = float(np.clip((y1 - y0) / 320.0, 0.6, 1.3))
    return t.astype(np.float32), (cx, cy), int(person.sum()), size_factor


def _roi(m2d):
    cols = np.flatnonzero(np.any(m2d > 0.003, axis=0))
    rows = np.flatnonzero(np.any(m2d > 0.003, axis=1))
    if len(cols) == 0 or len(rows) == 0:
        return None
    return slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1)


def compose_dissolve(person_f, bg_f, m2d, t_map, p):
    out = person_f.copy()
    roi = _roi(m2d)
    if roi is None:
        return out
    m3 = np.clip(m2d[roi] * 2.0, 0.0, 1.0)[:, :, None]   # weiche Maskenränder sicher mit abdecken
    a = np.clip((p - t_map[roi]) / DISSOLVE_SOFTNESS, 0.0, 1.0)[:, :, None]
    edge = 4.0 * a * (1.0 - a)
    pf = person_f[roi]
    person_part = pf * (1.0 - 0.8 * edge * m3)   # Kante wird dunkel (Rauch/Asche)
    hidden = a * m3
    out[roi] = hidden * bg_f[roi] + (1.0 - hidden) * person_part
    return out


def compose_gone(frame_f, bg_f, m2d):
    out = frame_f.copy()
    roi = _roi(m2d)
    if roi is None:
        return out
    m3 = np.clip(m2d[roi] * 2.0, 0.0, 1.0)[:, :, None]
    out[roi] = m3 * bg_f[roi] + (1.0 - m3) * frame_f[roi]
    return out


def estimate_gain(frame, bg_f, m2d, gain):
    """Passt Helligkeit des Hintergrunds an (Kamera-Belichtung ändert sich)."""
    free = (m2d < 0.02).astype(np.uint8)
    if int(free.sum()) < 2000:
        return gain
    fm = np.array(cv2.mean(frame, mask=free)[:3], dtype=np.float32)
    bm = np.array(cv2.mean(bg_f, mask=free)[:3], dtype=np.float32)
    g = np.clip(fm / np.maximum(bm, 1.0), 0.8, 1.25)
    return 0.9 * gain + 0.1 * g


def get_face_data(face_res):
    if not face_res.multi_face_landmarks:
        return None
    flm = face_res.multi_face_landmarks[0].landmark
    eyes = []
    for iris_idx, lc, rc, contour in [(468, 33, 133, EYE_LEFT), (473, 362, 263, EYE_RIGHT)]:
        ix, iy = flm[iris_idx].x * W, flm[iris_idx].y * H
        ew = math.hypot((flm[lc].x - flm[rc].x) * W, (flm[lc].y - flm[rc].y) * H)
        poly = np.array([[int(flm[i].x * W), int(flm[i].y * H)] for i in contour], dtype=np.int32)
        eyes.append((ix, iy, ew, poly))
    mx = (flm[13].x + flm[14].x) / 2 * W
    my = (flm[13].y + flm[14].y) / 2 * H
    mw = math.hypot((flm[61].x - flm[291].x) * W, (flm[61].y - flm[291].y) * H)
    return eyes, (mx, my, mw)


def draw_mangekyo(output, ms_png, eyes, elapsed):
    if not eyes:
        return
    m = np.zeros((H, W), dtype=np.float32)
    for _, _, _, poly in eyes:
        cv2.fillPoly(m, [poly], 1.0)
    m = cv2.dilate(m, np.ones((5, 5), np.uint8), iterations=1)
    m = cv2.GaussianBlur(m, (5, 5), 0)
    t = min(1.0, elapsed / EYES_DURATION)
    spin = 420.0 * (1.0 - (1.0 - t) ** 2)
    fade = min(1.0, elapsed / 0.20)
    layer = output.copy()
    for ix, iy, ew, _ in eyes:
        scale = max(0.08, (ew * 0.62) / 124.0)
        overlay_png(layer, ms_png, ix, iy, scale=scale, angle=spin)
    m3 = (m * fade)[:, :, None]
    output[:] = (m3 * layer + (1.0 - m3) * output).astype(np.uint8)


def mouth_alpha(t_rel):
    up = smoothstep((t_rel - (EYES_DURATION - 0.35)) / 0.25)
    down = 1.0 - smoothstep((t_rel - (EYES_DURATION + 0.9)) / 0.5)
    return 0.9 * up * down


def draw_dark_mouth(img, mouth, alpha):
    """Dunkler Mundraum, aus dem die Krähe kommt."""
    if not mouth or alpha <= 0.01:
        return
    mx, my, mw = mouth
    m = np.zeros((H, W), dtype=np.float32)
    cv2.ellipse(m, (int(mx), int(my)), (max(3, int(mw * 0.36)), max(2, int(mw * 0.17))),
                0, 0, 360, 1.0, -1, cv2.LINE_AA)
    m = cv2.GaussianBlur(m, (7, 7), 0)[:, :, None] * alpha
    col = np.array([8, 8, 12], np.float32)
    img[:] = (m * col + (1.0 - m) * img).astype(np.uint8)


def spawn_from_front(front, rate, frames, center, size_factor):
    ys, xs = np.nonzero(front)
    if len(xs) == 0 or not frames:
        return []
    n = min(MAX_SPAWN_PER_FRAME, int(np.random.binomial(len(xs), min(1.0, rate))))
    if n <= 0:
        return []
    idx = np.random.choice(len(xs), size=min(n, len(xs)), replace=False)
    return [CrowParticle(xs[i], ys[i], frames, center, size_factor) for i in idx]


def spawn_converging(front, rate, frames, center, size_factor):
    ys, xs = np.nonzero(front)
    if len(xs) == 0 or not frames:
        return []
    n = min(MAX_SPAWN_PER_FRAME, int(np.random.binomial(len(xs), min(1.0, rate))))
    if n <= 0:
        return []
    idx = np.random.choice(len(xs), size=min(n, len(xs)), replace=False)
    return [ConvergingCrow(xs[i], ys[i], frames, center, size_factor) for i in idx]


# ---------------------------------------------------------
# 4. HAUPTPROGRAMM
# ---------------------------------------------------------
def main():
    generate_assets(overwrite=OVERWRITE_ASSETS)
    ms_png = cv2.imread(os.path.join(ASSETS_DIR, MS_FILE), cv2.IMREAD_UNCHANGED)
    crow_frames = load_crow_sprites()
    feather_sprite = make_feather_sprite()

    mp_hands = mp.solutions.hands
    mp_face = mp.solutions.face_mesh
    mp_seg = mp.solutions.selfie_segmentation
    hands = mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.65, min_tracking_confidence=0.55)
    face_mesh = mp_face.FaceMesh(max_num_faces=1, refine_landmarks=True, min_detection_confidence=0.55)
    segmenter = mp_seg.SelfieSegmentation(model_selection=1)

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
    ret, first = cap.read()
    if not ret:
        print("Kamera konnte nicht geöffnet werden.")
        return
    background = cv2.flip(cv2.resize(first, (W, H)), 1).astype(np.float32)

    state = "CALIBRATE"  # CALIBRATE -> NORMAL -> EYES -> DISSOLVING -> GONE -> (R) REFORMING -> NORMAL
    calib_start = time.time()
    calib_frames = deque(maxlen=10)
    trigger_time = dissolve_start = 0.0
    t_map = None
    center = (W / 2, H / 2)
    size_factor = 1.0
    crow_rate = feather_rate = 0.0
    p_prev = -0.001
    p_cur = 0.0
    last_t = 0.0
    prev_mask = None
    last_eyes, last_mouth = None, None
    gain = np.ones(3, dtype=np.float32)
    frame_count = 0
    crows, feathers = [], []

    print("==========================================================")
    print("Itachi Jutsu Cam gestartet!")
    print(f"Geh jetzt {CALIBRATE_SECONDS:.0f} Sekunden komplett aus dem Bild,")
    print("damit der leere Hintergrund aufgenommen wird.")
    print("  [B] = Hintergrund neu aufnehmen (aus dem Bild gehen!)")
    print("  [R] = Wieder sichtbar werden (Effekt rückwärts)")
    print("  [T] = Effekt-Test   [Q] = Beenden")
    print("Tipp: Mund beim Auslösen leicht öffnen, dann wirkt die Mund-Krähe am besten.")
    print("==========================================================")

    try:
        with pyvirtualcam.Camera(width=W, height=H, fps=30) as cam:
            print(f"Virtuelle Kamera aktiv: {cam.device}")
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                frame = cv2.flip(cv2.resize(frame, (W, H)), 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                output = frame.copy()
                now = time.time()
                status_extra = ""

                if state == "CALIBRATE":
                    left = CALIBRATE_SECONDS - (now - calib_start)
                    calib_frames.append(frame.copy())
                    status_extra = f" | Aus dem Bild gehen: {max(0, left):.1f}s"
                    if left <= 0:
                        background = np.mean(np.stack(list(calib_frames)).astype(np.float32), axis=0)
                        state = "NORMAL"
                        print("Hintergrund gespeichert.")

                elif state == "NORMAL":
                    hand_res = hands.process(rgb)
                    if hand_res.multi_hand_landmarks and len(hand_res.multi_hand_landmarks) == 2:
                        lm1 = hand_res.multi_hand_landmarks[0].landmark
                        lm2 = hand_res.multi_hand_landmarks[1].landmark
                        tip_dist = math.hypot(lm1[8].x - lm2[8].x, lm1[8].y - lm2[8].y)
                        wrist_dist = math.hypot(lm1[0].x - lm2[0].x, lm1[0].y - lm2[0].y)
                        fingers_up = lm1[8].y < lm1[6].y and lm2[8].y < lm2[6].y
                        if tip_dist < 0.12 and wrist_dist < 0.30 and fingers_up:
                            state, trigger_time = "EYES", now
                            last_eyes = last_mouth = None
                    # Hintergrund lernt laufend nach (nur wo keine Person ist)
                    frame_count += 1
                    if frame_count % 4 == 0 and state == "NORMAL":
                        seg = segmenter.process(rgb)
                        wide = build_solid_mask(seg.segmentation_mask, 0.2, 25)
                        free = wide < 0.02
                        ff = frame.astype(np.float32)
                        background[free] += LEARN_RATE * (ff[free] - background[free])

                elif state == "EYES":
                    t_rel = now - trigger_time
                    fd = get_face_data(face_mesh.process(rgb))
                    if fd:
                        last_eyes, last_mouth = fd
                    draw_mangekyo(output, ms_png, last_eyes, t_rel)
                    draw_dark_mouth(output, last_mouth, mouth_alpha(t_rel))

                    if t_rel >= EYES_DURATION:
                        seg = segmenter.process(rgb)
                        m2d = build_solid_mask(seg.segmentation_mask)
                        prev_mask = m2d
                        t_map, center, n_person, size_factor = build_dissolve_map(m2d, DISSOLVE_MODE)
                        crow_rate = TOTAL_CROWS / max(1, n_person)
                        feather_rate = TOTAL_FEATHERS / max(1, n_person)
                        p_prev = -0.001
                        dissolve_start = now
                        mx, my = (last_mouth[0], last_mouth[1]) if last_mouth else center
                        crows.append(BigCrow(mx, my, crow_frames))
                        state = "DISSOLVING"

                elif state == "REFORMING":
                    seg = segmenter.process(rgb)
                    m2d = build_solid_mask(seg.segmentation_mask)
                    if prev_mask is not None:
                        m2d = 0.55 * prev_mask + 0.45 * m2d
                    prev_mask = m2d
                    gain = estimate_gain(frame, background, m2d, gain)
                    bg_adj = np.clip(background * gain, 0, 255)

                    dt = now - last_t
                    last_t = now
                    p_before = p_cur
                    p_cur = max(-0.001, p_cur - dt / REFORM_DURATION * (1.0 + DISSOLVE_SOFTNESS))
                    out_f = compose_dissolve(frame.astype(np.float32), bg_adj, m2d, t_map, max(0.0, p_cur))
                    front = (m2d > 0.5) & (t_map > p_cur) & (t_map <= p_before)
                    crows.extend(spawn_converging(front, crow_rate, crow_frames, center, size_factor))
                    output = np.clip(out_f, 0, 255).astype(np.uint8)
                    if p_cur <= 0.0:
                        state = "NORMAL"
                        prev_mask = None

                elif state in ("DISSOLVING", "GONE"):
                    seg = segmenter.process(rgb)
                    m2d = build_solid_mask(seg.segmentation_mask)
                    if prev_mask is not None:
                        m2d = 0.55 * prev_mask + 0.45 * m2d
                    prev_mask = m2d
                    gain = estimate_gain(frame, background, m2d, gain)
                    bg_adj = np.clip(background * gain, 0, 255)

                    if state == "DISSOLVING":
                        t_rel = now - trigger_time
                        person = frame.copy()
                        fd = get_face_data(face_mesh.process(rgb))
                        if fd:
                            last_eyes, last_mouth = fd
                        draw_mangekyo(person, ms_png, last_eyes, EYES_DURATION)
                        draw_dark_mouth(person, last_mouth, mouth_alpha(t_rel))

                        prog = max(0.0, (now - dissolve_start - DISSOLVE_DELAY) / DISSOLVE_DURATION)
                        p = smoothstep(prog) * (1.0 + DISSOLVE_SOFTNESS)
                        out_f = compose_dissolve(person.astype(np.float32), bg_adj, m2d, t_map, p)

                        front = (m2d > 0.5) & (t_map > p_prev) & (t_map <= p)
                        crows.extend(spawn_from_front(front, crow_rate, crow_frames, center, size_factor))
                        if np.any(front):
                            fys, fxs = np.nonzero(front)
                            nf = min(6, int(np.random.binomial(len(fxs), min(1.0, feather_rate))))
                            if nf > 0:
                                for i in np.random.choice(len(fxs), size=min(nf, len(fxs)), replace=False):
                                    feathers.append(Feather(fxs[i], fys[i], feather_sprite))
                        p_prev = p
                        p_cur = p

                        dim = 1.0 - SCENE_DARKEN * math.sin(math.pi * min(1.0, prog))
                        out_f *= dim
                        if prog >= 1.0:
                            state = "GONE"
                    else:
                        out_f = compose_gone(frame.astype(np.float32), bg_adj, m2d)
                    output = np.clip(out_f, 0, 255).astype(np.uint8)

                feathers = [f for f in feathers if f.update_and_draw(output)]
                crows = [c for c in crows if c.update_and_draw(output)]

                cam.send(cv2.cvtColor(output, cv2.COLOR_BGR2RGB))
                cam.sleep_until_next_frame()

                preview = output.copy()
                cv2.putText(preview, f"{state} | Raben: {len(crows)}{status_extra} | [B] [R] [T] [Q]",
                            (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 220, 255), 1)
                cv2.imshow("Itachi Jutsu Cam", preview)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord("b"):
                    background = frame.astype(np.float32)
                    gain[:] = 1.0
                    print("Neuer leerer Hintergrund gespeichert!")
                elif key == ord("r"):
                    if state in ("DISSOLVING", "GONE") and t_map is not None:
                        state = "REFORMING"      # Effekt rückwärts: Raben fliegen zurück, du wirst sichtbar
                        last_t = now
                        feathers.clear()
                    elif state in ("EYES", "REFORMING"):
                        state = "NORMAL"
                        prev_mask = None
                        last_eyes = last_mouth = None
                        crows.clear()
                        feathers.clear()
                elif key == ord("t") and state == "NORMAL":
                    state, trigger_time = "EYES", now
                    last_eyes = last_mouth = None
    finally:
        cap.release()
        cv2.destroyAllWindows()
        hands.close()
        face_mesh.close()
        segmenter.close()


if __name__ == "__main__":
    main()
