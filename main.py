# -*- coding: utf-8 -*-
# Flag Hero: War
# أمر التثبيت:
#   pip install pygame PyOpenGL numpy
# التشغيل:
#   python main.py

import os
import sys
import math
import json
import time
import random
import ctypes
from dataclasses import dataclass

import numpy as np
import pygame
from OpenGL.GL import *
from OpenGL.GL import shaders as gl_shaders

# ============================================================
# الثوابت العامة
# ============================================================
GAME_TITLE = "Flag Hero: War"
SCREEN_W, SCREEN_H = 854, 480
TARGET_FPS = 60
MAX_DT = 1.0 / 20.0
SAVE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "flag_hero_save.json")
SAMPLE_RATE = 44100
GRAVITY = 18.0
PLAYER_HEIGHT = 1.8
TOTAL_LEVELS = 100
TAU = math.pi * 2.0

# إعدادات الجودة: حجم الخامة والظل وكثافة التفاصيل
QUALITY_PRESETS = {
    "low": {"tex": 128, "shadow": 0, "leaves": 0.35, "grass": 0.25, "detail_dist": 28.0, "view_dist": 110.0},
    "medium": {"tex": 256, "shadow": 1024, "leaves": 0.65, "grass": 0.6, "detail_dist": 45.0, "view_dist": 150.0},
    "high": {"tex": 512, "shadow": 2048, "leaves": 1.0, "grass": 1.0, "detail_dist": 65.0, "view_dist": 200.0},
}


# ============================================================
# دوال رياضية مساعدة للخامات
# ============================================================
def clamp01(x):
    return np.clip(x, 0.0, 1.0)


def smoothstep(e0, e1, x):
    t = clamp01((x - e0) / (e1 - e0))
    return t * t * (3.0 - 2.0 * t)


def rgb(r, g, b):
    return np.array([r, g, b], dtype=np.float32) / 255.0


def mix(a, b, t):
    # دمج لونين حسب قناع ثنائي الأبعاد
    t = np.asarray(t, dtype=np.float32)
    if t.ndim == 2:
        t = t[..., None]
    return a * (1.0 - t) + b * t


def color_ramp(t, stops):
    # تدرج لوني من عدة نقاط (موضع، لون)
    positions = [s[0] for s in stops]
    channels = [np.interp(t, positions, [s[1][i] for s in stops]) for i in range(3)]
    return np.stack(channels, axis=-1).astype(np.float32)


def uv_grid(size):
    axis = (np.arange(size, dtype=np.float32) + 0.5) / size
    return np.meshgrid(axis, axis)


def wrap_delta(d):
    # أقصر مسافة على سطح متكرر
    return d - np.round(d)


# ============================================================
# توليد الضوضاء (قابلة للتكرار بدون خطوط فاصلة)
# ============================================================
class Noise:
    def __init__(self, seed=1337):
        self.seed = seed
        self.cache = {}

    def lattice(self, px, py, salt):
        key = (px, py, salt)
        if key not in self.cache:
            rng = np.random.default_rng([self.seed, px, py, salt])
            self.cache[key] = rng.random((py, px, 3)).astype(np.float32)
        return self.cache[key]

    def _cells(self, u, v, px, py):
        x, y = u * px, v * py
        xi, yi = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
        xf, yf = (x - xi).astype(np.float32), (y - yi).astype(np.float32)
        return xi % px, yi % py, (xi + 1) % px, (yi + 1) % py, xf, yf

    def value(self, u, v, px, py, salt=0):
        g = self.lattice(px, py, salt)[..., 0]
        x0, y0, x1, y1, xf, yf = self._cells(u, v, px, py)
        sx = xf * xf * (3 - 2 * xf)
        sy = yf * yf * (3 - 2 * yf)
        top = g[y0, x0] * (1 - sx) + g[y0, x1] * sx
        bottom = g[y1, x0] * (1 - sx) + g[y1, x1] * sx
        return top * (1 - sy) + bottom * sy

    def perlin(self, u, v, px, py, salt=0):
        ang = self.lattice(px, py, salt)[..., 1] * TAU
        gx, gy = np.cos(ang), np.sin(ang)
        x0, y0, x1, y1, xf, yf = self._cells(u, v, px, py)
        n00 = gx[y0, x0] * xf + gy[y0, x0] * yf
        n10 = gx[y0, x1] * (xf - 1) + gy[y0, x1] * yf
        n01 = gx[y1, x0] * xf + gy[y1, x0] * (yf - 1)
        n11 = gx[y1, x1] * (xf - 1) + gy[y1, x1] * (yf - 1)
        sx = xf * xf * xf * (xf * (xf * 6 - 15) + 10)
        sy = yf * yf * yf * (yf * (yf * 6 - 15) + 10)
        top = n00 * (1 - sx) + n10 * sx
        bottom = n01 * (1 - sx) + n11 * sx
        return clamp01((top * (1 - sy) + bottom * sy) * 0.72 + 0.5)

    def fbm(self, u, v, px, py, octaves=4, salt=0, kind="perlin", gain=0.5):
        func = self.perlin if kind == "perlin" else self.value
        total = np.zeros_like(u, dtype=np.float32)
        amp, norm = 1.0, 0.0
        for o in range(octaves):
            total += amp * func(u, v, px << o, py << o, salt + o * 17)
            norm += amp
            amp *= gain
        return total / norm

    def worley(self, u, v, cells, salt=0):
        # ضوضاء خلوية: أقرب مسافة وثاني أقرب مسافة ورقم الخلية
        pts = self.lattice(cells, cells, salt + 991)
        x, y = u * cells, v * cells
        xi, yi = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
        f1 = np.full(u.shape, 9.0, dtype=np.float32)
        f2 = np.full(u.shape, 9.0, dtype=np.float32)
        ident = np.zeros(u.shape, dtype=np.float32)
        for oy in (-1, 0, 1):
            for ox in (-1, 0, 1):
                cx, cy = (xi + ox) % cells, (yi + oy) % cells
                p = pts[cy, cx]
                dx = xi + ox + p[..., 0] - x
                dy = yi + oy + p[..., 1] - y
                d = np.sqrt(dx * dx + dy * dy).astype(np.float32)
                closer = d < f1
                f2 = np.where(closer, f1, np.minimum(f2, d))
                ident = np.where(closer, p[..., 2], ident)
                f1 = np.where(closer, d, f1)
        return f1, f2, ident


# ============================================================
# رسم الشقوق المتعرجة على قناع متكرر
# ============================================================
def stamp_disk(mask, x, y, radius, strength):
    n = mask.shape[0]
    r = int(math.ceil(radius))
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            d = math.hypot(dx, dy)
            if d <= radius + 0.3:
                iy, ix = (int(y) + dy) % n, (int(x) + dx) % n
                value = strength * (1.0 - 0.45 * d / (radius + 0.3))
                if value > mask[iy, ix]:
                    mask[iy, ix] = value


def draw_cracks(size, rng, count, length, width, direction=None, spread=0.55, branch=0.02):
    mask = np.zeros((size, size), dtype=np.float32)
    scale = size / 512.0
    queue = []
    for _ in range(count):
        ang = rng.uniform(0, TAU) if direction is None else direction + rng.uniform(-0.15, 0.15)
        steps = int(length * scale * rng.uniform(0.5, 1.3))
        queue.append((rng.uniform(0, size), rng.uniform(0, size), ang, steps, width * scale, 0))
    while queue:
        x, y, base, steps, w, depth = queue.pop()
        ang = base
        for i in range(steps):
            ang += rng.uniform(-spread, spread)
            ang += (base - ang) * 0.2
            x += math.cos(ang)
            y += math.sin(ang)
            taper = 1.0 - i / max(steps, 1)
            stamp_disk(mask, x, y, w * taper, 0.45 + 0.55 * taper)
            if depth < 2 and rng.random() < branch:
                side = base + rng.choice([-1.0, 1.0]) * rng.uniform(0.5, 1.2)
                queue.append((x, y, side, int(steps * 0.4), w * 0.65, depth + 1))
    return mask


# ============================================================
# تجميع الخامة: اللون + Normal Map + Roughness
# ============================================================
@dataclass
class TextureData:
    name: str
    albedo: np.ndarray        # RGBA ثمانية بت (ألفا = الشفافية)
    normal_rough: np.ndarray  # RGB للنورمال و A للخشونة


def normal_from_height(height, strength):
    # حساب النورمال من اختلاف الارتفاع بين البكسلات المتجاورة
    k = strength * height.shape[0] / 512.0
    dx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * 0.5 * k
    dy = (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)) * 0.5 * k
    n = np.stack([-dx, -dy, np.ones_like(height)], axis=-1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return n * 0.5 + 0.5


def to_bytes(a):
    return (clamp01(a) * 255.0 + 0.5).astype(np.uint8)


def finalize_texture(name, color, height, rough, strength, alpha=None):
    if alpha is None:
        alpha = np.ones(height.shape, dtype=np.float32)
    albedo = np.dstack([to_bytes(color), to_bytes(alpha)])
    normal = normal_from_height(height, strength)
    nr = np.dstack([to_bytes(normal), to_bytes(rough)])
    return TextureData(name, np.ascontiguousarray(albedo), np.ascontiguousarray(nr))


# ============================================================
# 1) خشب الألواح
# ============================================================
def texture_wood(size, noise, rng, crate=True):
    u, v = uv_grid(size)
    planks = 4
    idx = np.floor(u * planks).astype(np.int64) % planks
    local = (u * planks) % 1.0
    shift = rng.random(planks).astype(np.float32)[idx]
    tone = rng.uniform(0.82, 1.15, planks).astype(np.float32)[idx]
    vv = (v + shift) % 1.0
    warp = noise.fbm(u, vv, 4, 3, 4, salt=11)
    knot_mask = np.zeros_like(u)
    knot_rings = np.zeros_like(u)
    bend = np.zeros_like(u)
    for _ in range(5):
        p = rng.integers(0, planks)
        kx = (p + rng.uniform(0.3, 0.7)) / planks
        ky = rng.uniform(0.15, 0.85)
        dx = wrap_delta(u - kx) * 1.8
        dy = wrap_delta(v - ky)
        d = np.sqrt(dx * dx + dy * dy)
        radius = rng.uniform(0.022, 0.04)
        knot_mask = np.maximum(knot_mask, 1.0 - smoothstep(radius * 0.7, radius, d))
        halo = 1.0 - smoothstep(radius, radius * 3.5, d)
        knot_rings = np.maximum(knot_rings, halo * (0.5 + 0.5 * np.sin(d / radius * 9.0)))
        bend += halo * 1.6
    phase = local * 7.0 + warp * 5.0 + bend + shift * 3.0
    rings = 0.5 + 0.5 * np.sin(phase * TAU)
    fine = noise.fbm(u, vv, 96, 6, 3, salt=23, kind="value")
    color = color_ramp(rings * 0.65 + fine * 0.35, [
        (0.0, rgb(82, 52, 30)), (0.45, rgb(128, 87, 50)), (1.0, rgb(174, 130, 82))])
    color *= tone[..., None]
    color = mix(color, rgb(72, 45, 27), knot_rings * 0.75)
    color = mix(color, rgb(38, 23, 14), knot_mask)
    cracks = draw_cracks(size, rng, 14, 90, 1.1, direction=math.pi / 2, spread=0.2, branch=0.004)
    color = mix(color, rgb(30, 19, 11), cracks * 0.9)
    edge = np.minimum(local, 1.0 - local)
    gap = 1.0 - smoothstep(0.008, 0.035, edge)
    color = mix(color, rgb(24, 16, 10), gap)
    height = 0.55 + rings * 0.08 + fine * 0.12 - cracks * 0.3 - gap * 0.5 + knot_mask * 0.08
    rough = 0.72 + fine * 0.15
    if crate:
        # مسامير معدنية عند أطراف الألواح
        for py in (0.055, 0.945):
            dx = (local - 0.5) / planks
            d = np.sqrt(dx * dx + wrap_delta(v - py) ** 2)
            head = 1.0 - smoothstep(0.011, 0.015, d)
            stain = (1.0 - smoothstep(0.014, 0.038, d)) * (1.0 - head)
            color = mix(color, rgb(75, 42, 25), stain * 0.6)
            color = mix(color, rgb(132, 130, 126), head)
            height = height + head * 0.3 * (1.0 - clamp01(d / 0.016))
            rough = rough * (1.0 - head) + 0.35 * head
    return finalize_texture("wood", color, height, rough, 5.0)


# ============================================================
# 2) لحاء الشجر
# ============================================================
def texture_bark(size, noise, rng):
    u, v = uv_grid(size)
    wu = u + (noise.fbm(u, v, 4, 4, 4, salt=31) - 0.5) * 0.22
    ridge_a = np.abs(noise.perlin(wu, v, 11, 3, salt=32) - 0.5)
    ridge_b = np.abs(noise.perlin(wu, v, 19, 5, salt=33) - 0.5)
    furrow = 1.0 - smoothstep(0.015, 0.14, ridge_a)
    furrow = np.maximum(furrow, (1.0 - smoothstep(0.01, 0.09, ridge_b)) * 0.7)
    grain = noise.fbm(u, v, 48, 24, 4, salt=34)
    bumps = noise.fbm(wu, v, 14, 18, 3, salt=35)
    hline = np.abs(noise.perlin(u, v + bumps * 0.04, 7, 30, salt=36) - 0.5)
    hcrack = (1.0 - smoothstep(0.012, 0.05, hline)) * smoothstep(0.48, 0.62, grain)
    color = color_ramp(grain * 0.6 + bumps * 0.4, [
        (0.2, rgb(62, 48, 37)), (0.5, rgb(100, 82, 65)), (0.8, rgb(137, 124, 108))])
    grey = noise.fbm(u, v, 5, 3, 3, salt=37)
    color = mix(color, rgb(112, 108, 101), smoothstep(0.5, 0.7, grey) * 0.55)
    peel = smoothstep(0.61, 0.68, noise.fbm(wu, v, 9, 7, 4, salt=38)) * (1.0 - furrow)
    color = mix(color, rgb(170, 141, 105), peel * 0.85)
    color = mix(color, rgb(27, 20, 15), furrow * 0.88)
    color = mix(color, rgb(36, 27, 20), hcrack * 0.75)
    moss_noise = noise.fbm(u, v, 8, 8, 4, salt=39)
    moss = smoothstep(0.65, 0.95, furrow) * smoothstep(0.5, 0.62, moss_noise)
    color = mix(color, rgb(82, 101, 55), moss * 0.8)
    height = 0.7 - furrow * 0.6 + bumps * 0.25 + grain * 0.12 - hcrack * 0.2 + peel * 0.1
    rough = 0.9 + grain * 0.08
    return finalize_texture("bark", color, height, rough, 9.0)


# ============================================================
# 3) ورق الشجر (آلاف الأوراق المنفصلة بخلفية شفافة)
# ============================================================
def texture_leaves(size, noise, rng, count=1700):
    color = np.zeros((size, size, 3), dtype=np.float32) + rgb(55, 82, 34)
    alpha = np.zeros((size, size), dtype=np.float32)
    height = np.zeros((size, size), dtype=np.float32)
    for i in range(count):
        cx, cy = rng.uniform(0, size), rng.uniform(0, size)
        half_len = rng.uniform(0.014, 0.03) * size
        half_wid = half_len * rng.uniform(0.34, 0.5)
        ang = rng.uniform(0, TAU)
        reach = int(half_len) + 2
        offs = np.arange(-reach, reach + 1)
        gx, gy = np.meshgrid(offs, offs)
        a = gx * math.cos(ang) + gy * math.sin(ang)
        b = -gx * math.sin(ang) + gy * math.cos(ang)
        t = a / half_len
        profile = half_wid * np.power(np.clip(1.0 - t * t, 0.0, 1.0), 0.9)
        inside = (np.abs(t) < 1.0) & (np.abs(b) <= profile)
        if not inside.any():
            continue
        ix = (int(cx) + gx[inside]) % size
        iy = (int(cy) + gy[inside]) % size
        level = cy / size + rng.uniform(-0.18, 0.18)
        leaf = color_ramp(level, [
            (0.0, rgb(146, 170, 62)), (0.5, rgb(86, 128, 45)), (1.0, rgb(38, 72, 30))])
        roll = rng.random()
        if roll < 0.025:
            leaf = rgb(190, 163, 50)
        elif roll < 0.045:
            leaf = rgb(126, 86, 42)
        side = b[inside] / max(half_wid, 1.0)
        shade = 0.92 + 0.14 * side + (i / count - 0.5) * 0.3
        midrib = (np.abs(b[inside]) < max(0.55, size / 900.0)).astype(np.float32)
        px = leaf[None, :] * shade[:, None]
        px = px * (1.0 - midrib[:, None] * 0.5) + rgb(170, 185, 100) * midrib[:, None] * 0.5
        color[iy, ix] = px
        alpha[iy, ix] = 1.0
        height[iy, ix] = 0.3 + 0.5 * (i / count) + 0.15 * (1.0 - np.abs(side)) - midrib * 0.06
    u, v = uv_grid(size)
    speckle = noise.fbm(u, v, 64, 64, 2, salt=41, kind="value")
    color *= (0.9 + speckle * 0.2)[..., None]
    rough = 0.62 + speckle * 0.2
    return finalize_texture("leaves", color, height, rough, 3.0, alpha)


# ============================================================
# 4) أسفلت الشارع (مع خطوط اختيارية)
# ============================================================
def texture_asphalt(size, noise, rng, markings=False):
    u, v = uv_grid(size)
    base = noise.fbm(u, v, 6, 6, 5, salt=51)
    color = mix(rgb(48, 48, 50), rgb(72, 71, 70), base)
    height = base * 0.15 + 0.4
    for cells, salt in ((96, 52), (48, 53)):
        f1, _, ident = noise.worley(u, v, cells, salt=salt)
        stone = 1.0 - smoothstep(0.22, 0.4, f1)
        light = stone * (ident > 0.72)
        dark = stone * (ident < 0.22)
        color = mix(color, rgb(134, 130, 122), light * 0.7)
        color = mix(color, rgb(27, 27, 29), dark * 0.75)
        height += stone * 0.14
    rough = 0.9 + (base - 0.5) * 0.1
    # ترقيعات مستطيلة أدكن
    for _ in range(3):
        cx, cy = rng.random(), rng.random()
        hw, hh = rng.uniform(0.07, 0.15), rng.uniform(0.05, 0.12)
        jag = (noise.fbm(u, v, 32, 32, 2, salt=54) - 0.5) * 0.02
        box = np.maximum(np.abs(wrap_delta(u - cx)) - hw, np.abs(wrap_delta(v - cy)) - hh) + jag
        patch = 1.0 - smoothstep(-0.003, 0.003, box)
        seam = 1.0 - smoothstep(0.002, 0.008, np.abs(box))
        color = mix(color, color * 0.66, patch)
        color = mix(color, rgb(22, 22, 23), seam * 0.8)
        height += patch * 0.05 - seam * 0.12
    cracks = draw_cracks(size, rng, 7, 190, 1.6, spread=0.75, branch=0.025)
    color = mix(color, rgb(16, 16, 17), cracks * 0.92)
    height -= cracks * 0.35
    # بقع زيت لامعة
    oil_noise = noise.fbm(u, v, 12, 12, 4, salt=55)
    for _ in range(4):
        dx, dy = wrap_delta(u - rng.random()), wrap_delta(v - rng.random())
        d = np.sqrt(dx * dx + dy * dy) + (oil_noise - 0.5) * 0.14
        oil = 1.0 - smoothstep(0.02, 0.065, d)
        color = mix(color, rgb(13, 12, 15), oil * 0.8)
        rough = rough * (1.0 - oil) + 0.22 * oil
    if markings:
        wear = noise.fbm(u, v, 24, 24, 4, salt=56)
        edge_jit = (noise.fbm(u, v, 40, 40, 2, salt=57) - 0.5) * 0.012
        paint = smoothstep(0.36, 0.56, wear) * (1.0 - cracks)
        dash = smoothstep(0.08, 0.11, (v * 2.0) % 1.0 + edge_jit * 4) \
            * (1.0 - smoothstep(0.62, 0.66, (v * 2.0) % 1.0 + edge_jit * 4))
        yellow = (1.0 - smoothstep(0.011, 0.016, np.abs(u - 0.5) + edge_jit)) * dash
        white = np.zeros_like(u)
        for lx in (0.07, 0.93):
            white = np.maximum(white, 1.0 - smoothstep(0.01, 0.015, np.abs(u - lx) + edge_jit))
        color = mix(color, rgb(188, 152, 52), yellow * paint * 0.9)
        color = mix(color, rgb(188, 186, 176), white * paint * 0.88)
        height += (yellow + white) * paint * 0.05
        dust_side = smoothstep(0.36, 0.5, np.abs(u - 0.5))
    else:
        dust_side = smoothstep(0.55, 0.8, noise.fbm(u, v, 3, 3, 3, salt=58))
    dust = dust_side * noise.fbm(u, v, 20, 20, 4, salt=59)
    color = mix(color, rgb(146, 128, 100), dust * 0.6)
    name = "road" if markings else "asphalt"
    return finalize_texture(name, color, height, rough, 4.5)


# ============================================================
# 5) رصيف وخرسانة
# ============================================================
def texture_concrete(size, noise, rng):
    u, v = uv_grid(size)
    cols, rows = 2, 4
    col = np.floor(u * cols).astype(np.int64) % cols
    row = np.floor(v * rows).astype(np.int64) % rows
    lu, lv = (u * cols) % 1.0, (v * rows) % 1.0
    tones = rng.uniform(0.9, 1.09, (rows, cols)).astype(np.float32)[row, col]
    cloud = noise.fbm(u, v, 5, 5, 5, salt=61)
    grain = noise.fbm(u, v, 80, 80, 3, salt=62, kind="value")
    color = mix(rgb(128, 124, 116), rgb(168, 163, 152), cloud) * tones[..., None]
    color *= (0.84 + grain * 0.32)[..., None]
    chip = smoothstep(0.55, 0.72, noise.fbm(u, v, 14, 14, 4, salt=63))
    edge = np.minimum(np.minimum(lu, 1 - lu) / cols, np.minimum(lv, 1 - lv) / rows)
    edge = edge - chip * 0.022
    gap = 1.0 - smoothstep(0.003, 0.009, edge)
    bevel = smoothstep(0.003, 0.02, edge)
    color = mix(color, rgb(58, 54, 48), gap)
    pits_f1, _, pits_id = noise.worley(u, v, 64, salt=64)
    pits = (1.0 - smoothstep(0.1, 0.25, pits_f1)) * (pits_id > 0.7)
    color = mix(color, rgb(88, 84, 77), pits * 0.7)
    damp = smoothstep(0.56, 0.7, noise.fbm(u, v, 4, 4, 5, salt=65))
    color = mix(color, color * 0.68, damp)
    cracks = draw_cracks(size, rng, 9, 110, 0.8, spread=0.6, branch=0.015)
    color = mix(color, rgb(62, 58, 52), cracks * 0.85)
    height = 0.2 + bevel * 0.45 + grain * 0.14 - pits * 0.15 - cracks * 0.22
    rough = 0.86 + grain * 0.1 - damp * 0.3
    # بقع علكة وغبار
    for _ in range(14):
        dx, dy = wrap_delta(u - rng.random()), wrap_delta(v - rng.random())
        r = rng.uniform(0.006, 0.015)
        gum = 1.0 - smoothstep(r * 0.75, r, np.sqrt(dx * dx + dy * dy * rng.uniform(0.7, 1.4)))
        shade = rgb(52, 50, 49) if rng.random() < 0.7 else rgb(176, 148, 146)
        color = mix(color, shade, gum * 0.82)
        height += gum * 0.05
    dust = smoothstep(0.5, 0.75, noise.fbm(u, v, 7, 7, 4, salt=66))
    color = mix(color, rgb(172, 153, 120), dust * 0.4)
    return finalize_texture("concrete", color, height, rough, 4.0)


# ============================================================
# 6) طوب أحمر
# ============================================================
def texture_brick(size, noise, rng):
    u, v = uv_grid(size)
    rows, cols = 10, 4
    wob_u = (noise.fbm(u, v, 16, 16, 3, salt=71) - 0.5) * 0.016
    wob_v = (noise.fbm(u, v, 16, 16, 3, salt=72) - 0.5) * 0.016
    vv = (v + wob_v) % 1.0
    row = np.floor(vv * rows).astype(np.int64) % rows
    x = (u + wob_u) * cols + (row % 2) * 0.5
    col = np.floor(x).astype(np.int64) % cols
    lu, lv = x % 1.0, (vv * rows) % 1.0
    palette = np.array([rgb(152, 66, 48), rgb(132, 58, 42), rgb(166, 82, 55),
                        rgb(118, 66, 48), rgb(144, 74, 46)], dtype=np.float32)
    pick = rng.integers(0, len(palette), (rows, cols))
    color = palette[pick[row, col]]
    color = color * rng.uniform(0.85, 1.14, (rows, cols)).astype(np.float32)[row, col][..., None]
    grain = noise.fbm(u, v, 64, 64, 3, salt=73, kind="value")
    blotch = noise.fbm(u, v, 12, 12, 4, salt=74)
    color *= (0.8 + grain * 0.4)[..., None]
    color = mix(color, rgb(70, 36, 30), smoothstep(0.58, 0.72, blotch) * 0.65)
    white = smoothstep(0.62, 0.76, noise.fbm(u, v, 9, 9, 5, salt=75))
    color = mix(color, rgb(198, 188, 175), white * 0.55)
    edge = np.minimum(np.minimum(lu, 1 - lu) / cols, np.minimum(lv, 1 - lv) / rows)
    edge = edge - smoothstep(0.52, 0.75, blotch) * 0.009
    brick = smoothstep(0.0045, 0.0085, edge)
    mortar = mix(rgb(126, 122, 114), rgb(164, 158, 146), grain)
    color = mix(mortar, color, brick)
    height = 0.2 + grain * 0.14 + smoothstep(0.004, 0.022, edge) * 0.55 + blotch * 0.1
    rough = 0.88 + grain * 0.1
    return finalize_texture("brick", color, height, rough, 6.0)


# ============================================================
# 7) حوائط البيوت المدهونة (v=1 هو أسفل الطابق)
# ============================================================
def texture_painted_wall(size, noise, rng, paint=(196, 172, 132), name="wall"):
    u, v = uv_grid(size)
    fade = noise.fbm(u, v, 3, 3, 5, salt=81)
    grain = noise.fbm(u, v, 72, 72, 3, salt=82, kind="value")
    base = rgb(*paint)
    color = mix(base * 0.88, clamp01(base * 1.1 + 0.04), fade)
    color *= (0.93 + grain * 0.14)[..., None]
    height = 0.6 + grain * 0.1 + fade * 0.04
    rough = 0.8 + grain * 0.12
    # خطوط رطوبة داكنة أسفل الحائط
    wet_noise = noise.fbm(u, v, 14, 4, 4, salt=83)
    wet = smoothstep(0.7, 0.98, v + (wet_noise - 0.5) * 0.4)
    color = mix(color, color * rgb(150, 140, 122), wet * 0.85)
    tide = 1.0 - smoothstep(0.004, 0.016, np.abs(v + (wet_noise - 0.5) * 0.4 - 0.78))
    color = mix(color, rgb(105, 90, 68), tide * 0.4)
    # تقشر يظهر تحته المحارة
    peel_field = noise.fbm(u, v, 6, 6, 5, salt=84) + wet * 0.07
    peel = smoothstep(0.64, 0.655, peel_field)
    lip = smoothstep(0.625, 0.64, peel_field) * (1.0 - peel)
    plaster = mix(rgb(142, 134, 122), rgb(178, 169, 154), grain)
    color = mix(color, clamp01(color * 1.2), lip)
    color = mix(color, plaster, peel)
    height += lip * 0.12 - peel * 0.2
    rough = np.maximum(rough, peel * 0.95)
    # أوساخ وخطوط سوداء نازلة
    streak = noise.fbm(u, v, 40, 2, 3, salt=85)
    drip = smoothstep(0.54, 0.74, streak) * smoothstep(0.08, 0.3, v) * (1 - smoothstep(0.6, 0.95, v))
    color = mix(color, rgb(64, 56, 46), drip * 0.5)
    cracks = draw_cracks(size, rng, 6, 140, 0.8, direction=math.pi / 2, spread=0.7, branch=0.02)
    color = mix(color, rgb(68, 58, 48), cracks * 0.8)
    height -= cracks * 0.25
    return finalize_texture(name, color, height, rough, 4.0)


# ============================================================
# أدوات مساعدة للتفاصيل: كتابة محفورة، مسامير، خياطة
# ============================================================
def text_mask(size, text, x, y, height):
    # يرسم نصًا بخط pygame المدمج ويحوله إلى قناع متكرر
    if not pygame.font.get_init():
        pygame.font.init()
    font = pygame.font.Font(None, max(8, int(height * size)))
    surf = font.render(text, True, (255, 255, 255), (0, 0, 0))
    arr = pygame.surfarray.array3d(surf)[..., 0].T.astype(np.float32) / 255.0
    mask = np.zeros((size, size), dtype=np.float32)
    h, w = min(arr.shape[0], size), min(arr.shape[1], size)
    rows = (int(y * size) + np.arange(h)) % size
    cols = (int(x * size) + np.arange(w)) % size
    mask[np.ix_(rows, cols)] = arr[:h, :w]
    return mask


def dot_shape(u, v, cx, cy, radius):
    # قرص ناعم يمثل مسمارًا أو دبوسًا
    d = np.sqrt(wrap_delta(u - cx) ** 2 + wrap_delta(v - cy) ** 2)
    return 1.0 - smoothstep(radius * 0.75, radius, d)


def box_distance(u, v, cx, cy, hw, hh):
    return np.maximum(np.abs(wrap_delta(u - cx)) - hw, np.abs(wrap_delta(v - cy)) - hh)


def stitch_line(u, v, dist, width=0.0025):
    # خط خياطة متقطع حول شكل معين
    dash = (np.sin((u + v) * TAU * 70) > -0.2).astype(np.float32)
    return (1.0 - smoothstep(width * 0.6, width, np.abs(dist))) * dash


# ============================================================
# 8) معدن السلاح والبلاستيك الأسود
# ============================================================
def texture_gun_metal(size, noise, rng):
    u, v = uv_grid(size)
    brush = noise.fbm(u, v, 4, 128, 3, salt=91, kind="value")
    cloud = noise.fbm(u, v, 6, 6, 4, salt=92)
    color = mix(rgb(48, 51, 55), rgb(78, 81, 86), cloud * 0.6 + brush * 0.4)
    height = 0.5 + brush * 0.04
    rough = 0.34 + cloud * 0.2
    scratches = draw_cracks(size, rng, 45, 45, 0.5, spread=0.05, branch=0.0)
    color = mix(color, rgb(168, 170, 172), scratches * 0.65)
    height -= scratches * 0.08
    rough -= scratches * 0.12
    for px, py in ((0.12, 0.2), (0.38, 0.72), (0.66, 0.18), (0.88, 0.62)):
        head = dot_shape(u, v, px, py, 0.022)
        slot = head * (1.0 - smoothstep(0.002, 0.005, np.abs(wrap_delta(v - py))))
        color = mix(color, rgb(112, 114, 118), head)
        color = mix(color, rgb(20, 20, 22), slot)
        height += head * 0.22 - slot * 0.18
    marks = np.maximum(text_mask(size, "FH-47  5.56x45", 0.08, 0.40, 0.06),
                       text_mask(size, "SN 204871  SAFE - AUTO", 0.42, 0.86, 0.045))
    color = mix(color, rgb(176, 176, 170), marks * 0.8)
    height -= marks * 0.14
    return finalize_texture("gun_metal", color, height, rough, 3.5)


def texture_gun_plastic(size, noise, rng):
    u, v = uv_grid(size)
    f1, _, ident = noise.worley(u, v, 64, salt=93)
    bumps = 1.0 - smoothstep(0.15, 0.55, f1)
    cloud = noise.fbm(u, v, 5, 5, 4, salt=94)
    color = mix(rgb(20, 21, 22), rgb(43, 43, 44), cloud)
    color *= (0.82 + bumps * 0.3 + ident * 0.08)[..., None]
    grooves = (1.0 - smoothstep(0.08, 0.2, np.abs((v * 14) % 1.0 - 0.5))) * (np.abs(u - 0.5) < 0.22)
    color = mix(color, rgb(10, 10, 11), grooves * 0.8)
    wear = smoothstep(0.62, 0.75, noise.fbm(u, v, 12, 12, 4, salt=95))
    color = mix(color, rgb(78, 76, 72), wear * 0.45)
    height = 0.4 + bumps * 0.18 - grooves * 0.3
    rough = 0.78 - wear * 0.25
    return finalize_texture("gun_plastic", color, height, rough, 4.0)


# ============================================================
# 9) قماش الزي العسكري والحزام
# ============================================================
CAMO_PALETTES = {
    "woodland": ((92, 98, 62), (58, 74, 42), (103, 78, 50), (38, 40, 30)),
    "desert": ((178, 156, 112), (146, 122, 86), (118, 96, 66), (198, 180, 140)),
    "urban": ((112, 116, 118), (78, 82, 86), (150, 150, 146), (42, 44, 48)),
    "enemy": ((116, 92, 66), (82, 62, 46), (66, 66, 46), (40, 30, 26)),
}


def texture_camo(size, noise, rng, palette="woodland"):
    u, v = uv_grid(size)
    colors = [rgb(*c) for c in CAMO_PALETTES[palette]]
    color = np.zeros((size, size, 3), dtype=np.float32) + colors[0]
    wu = u + (noise.fbm(u, v, 8, 8, 3, salt=101) - 0.5) * 0.14
    wv = v + (noise.fbm(u, v, 8, 8, 3, salt=102) - 0.5) * 0.14
    for i, level in ((1, 0.54), (2, 0.58), (3, 0.62)):
        blob = smoothstep(level, level + 0.012, noise.fbm(wu, wv, 4, 5, 4, salt=102 + i))
        color = mix(color, colors[i], blob)
    threads = min(128, size // 3)
    warp_t = np.sin(u * TAU * threads)
    weft_t = np.sin(v * TAU * threads)
    weave = np.where(np.sin(u * math.pi * threads) * np.sin(v * math.pi * threads) > 0, warp_t, weft_t)
    color *= (0.93 + weave * 0.07)[..., None]
    height = 0.5 + weave * 0.08 + noise.fbm(u, v, 6, 6, 4, salt=107) * 0.25
    # جيوب وياقة بخياطة
    for cx, cy, hw, hh in ((0.25, 0.42, 0.11, 0.1), (0.75, 0.42, 0.11, 0.1), (0.5, 0.06, 0.2, 0.035)):
        d = box_distance(u, v, cx, cy, hw, hh)
        inside = 1.0 - smoothstep(-0.003, 0.003, d)
        flap = box_distance(u, v, cx, cy - hh * 0.6, hw, hh * 0.35)
        stitch = np.maximum(stitch_line(u, v, d + 0.008), stitch_line(u, v, flap))
        color = mix(color, color * 1.08, inside)
        color = mix(color, color * 0.5, stitch)
        height += inside * 0.12 - stitch * 0.14
    dust = smoothstep(0.52, 0.72, noise.fbm(u, v, 5, 5, 5, salt=108))
    color = mix(color, rgb(154, 134, 102), dust * 0.45)
    rough = 0.94 - weave * 0.04
    return finalize_texture("camo_" + palette, color, height, rough, 3.5)


def texture_belt(size, noise, rng):
    u, v = uv_grid(size)
    weave = np.sin(u * TAU * 40) * np.sin(v * TAU * 40)
    grain = noise.fbm(u, v, 24, 24, 3, salt=109)
    color = mix(rgb(52, 50, 34), rgb(86, 80, 54), grain) * (0.9 + weave * 0.1)[..., None]
    height = 0.4 + weave * 0.1
    rough = 0.9 - grain * 0.05
    for edge_v in (0.22, 0.78):
        stitch = stitch_line(u, v, v - edge_v, 0.008)
        color = mix(color, rgb(150, 140, 104), stitch * 0.7)
        height -= stitch * 0.12
    outer = box_distance(u, v, 0.5, 0.5, 0.12, 0.36)
    ring = 1.0 - smoothstep(0.035, 0.045, np.abs(outer))
    pin = 1.0 - smoothstep(0.0, 0.008, box_distance(u, v, 0.5, 0.5, 0.11, 0.035))
    metal = np.maximum(ring, pin)
    color = mix(color, mix(rgb(118, 112, 96), rgb(188, 178, 148), grain), metal)
    height += metal * 0.35
    rough = rough * (1 - metal) + 0.3 * metal
    return finalize_texture("belt", color, height, rough, 4.0)


# ============================================================
# 10) جلد الإنسان (u=0.5 مقدمة الوجه، v=0 أعلى الرأس)
# ============================================================
def texture_skin(size, noise, rng, tone=(188, 138, 106), face=False, name="skin"):
    u, v = uv_grid(size)
    base = rgb(*tone)
    cloud = noise.fbm(u, v, 6, 6, 5, salt=111)
    color = mix(base * 0.9, clamp01(base * 1.08), cloud)
    f1, _, _ = noise.worley(u, v, 90, salt=112)
    pores = 1.0 - smoothstep(0.08, 0.3, f1)
    color *= (1.0 - pores * 0.07)[..., None]
    red = smoothstep(0.55, 0.75, noise.fbm(u, v, 9, 9, 4, salt=113)) * 0.2
    color = mix(color, rgb(176, 88, 76), red)
    rough = 0.58 + pores * 0.15
    if face:
        def blob(cx, cy, rx, ry):
            d = np.sqrt(((u - cx) / rx) ** 2 + ((v - cy) / ry) ** 2)
            return 1.0 - smoothstep(0.35, 1.0, d)
        flush = np.maximum(blob(0.5, 0.56, 0.035, 0.07),
                           np.maximum(blob(0.43, 0.6, 0.06, 0.07), blob(0.57, 0.6, 0.06, 0.07)))
        color = mix(color, rgb(178, 82, 70), flush * 0.4)
        color = mix(color, rgb(146, 78, 72), blob(0.5, 0.69, 0.045, 0.022) * 0.85)
        brows = np.maximum(blob(0.442, 0.465, 0.042, 0.018), blob(0.558, 0.465, 0.042, 0.018))
        color = mix(color, rgb(45, 30, 22), smoothstep(0.0, 0.5, brows) * 0.85)
        stubble = blob(0.5, 0.75, 0.15, 0.11) * (noise.value(u, v, 128, 128, 114) > 0.6)
        color = mix(color, rgb(72, 55, 46), stubble * 0.45)
    height = 0.5 - pores * 0.08 + cloud * 0.1
    return finalize_texture(name, color, height, rough, 2.0)


# ============================================================
# 11) أرض تراب وعشب
# ============================================================
def texture_ground(size, noise, rng):
    u, v = uv_grid(size)
    soil = noise.fbm(u, v, 7, 7, 5, salt=121)
    grain = noise.fbm(u, v, 72, 72, 3, salt=122, kind="value")
    color = mix(rgb(96, 72, 48), rgb(146, 116, 79), soil) * (0.8 + grain * 0.4)[..., None]
    height = 0.35 + soil * 0.2 + grain * 0.12
    density = smoothstep(0.48, 0.66, noise.fbm(u, v, 4, 4, 5, salt=123))
    blades = noise.fbm(u, v, 96, 40, 3, salt=124, kind="value")
    grass = density * smoothstep(0.34, 0.6, blades)
    green = color_ramp(blades, [(0.2, rgb(52, 70, 30)), (0.6, rgb(91, 112, 46)), (0.9, rgb(140, 142, 72))])
    color = mix(color, green, grass)
    height += grass * 0.18
    f1, _, ident = noise.worley(u, v, 40, salt=125)
    pebble = (1.0 - smoothstep(0.16, 0.28, f1)) * (ident > 0.8)
    color = mix(color, mix(rgb(108, 102, 92), rgb(170, 160, 142), grain), pebble)
    height += pebble * (0.35 - f1 * 0.6)
    # آثار عجلات بنقشة الإطار
    for cx in (0.3, 0.52):
        band = 1.0 - smoothstep(0.022, 0.032, np.abs(wrap_delta(u - cx - np.sin(v * TAU) * 0.025)))
        tread = band * (np.sin((v * 34 + np.abs(u - cx) * 16) * TAU) > 0.1)
        color = mix(color, color * 0.76, tread * 0.65)
        height -= band * 0.08 + tread * 0.1
    # آثار أقدام
    for i in range(9):
        cx = 0.74 + (0.035 if i % 2 else -0.035)
        dx, dy = wrap_delta(u - cx), wrap_delta(v - i / 9.0)
        foot = 1.0 - smoothstep(0.8, 1.0, np.sqrt((dx / 0.022) ** 2 + (dy / 0.042) ** 2))
        color = mix(color, color * 0.78, foot * 0.7)
        height -= foot * 0.14
    # أوراق جافة متناثرة
    for _ in range(55):
        dx, dy = wrap_delta(u - rng.random()), wrap_delta(v - rng.random())
        ang = rng.uniform(0, TAU)
        a = dx * math.cos(ang) + dy * math.sin(ang)
        b = -dx * math.sin(ang) + dy * math.cos(ang)
        leaf = 1.0 - smoothstep(0.8, 1.0, np.sqrt((a / 0.018) ** 2 + (b / 0.008) ** 2))
        tint = mix(rgb(132, 88, 38), rgb(184, 146, 68), float(rng.random()) * np.ones_like(u))
        color = mix(color, tint, leaf)
        color = mix(color, rgb(90, 60, 28), leaf * (np.abs(b) < 0.0012))
        height += leaf * 0.08
    rough = 0.93 + grain * 0.05
    return finalize_texture("ground", color, height, rough, 5.0)


# ============================================================
# 12) زجاج النوافذ (سليم، مضيء، مكسور)
# ============================================================
def texture_glass(size, noise, rng, mode="dark"):
    u, v = uv_grid(size)
    if mode == "lit":
        color = color_ramp(v, [(0.0, rgb(255, 214, 138)), (1.0, rgb(176, 118, 62))])
        curtain = smoothstep(0.55, 0.6, np.abs(u - 0.5) * 2 + np.sin(u * TAU * 9) * 0.05)
        color = mix(color, rgb(142, 72, 48), curtain * 0.8)
        alpha = np.full_like(u, 0.96)
    else:
        color = color_ramp(v, [(0.0, rgb(132, 164, 190)), (0.5, rgb(70, 92, 112)), (1.0, rgb(34, 44, 54))])
        alpha = np.full_like(u, 0.72)
    shine = (1.0 - smoothstep(0.02, 0.07, np.abs((u + v * 0.6) % 0.8 - 0.3)))
    color = mix(color, rgb(214, 230, 240), shine * 0.3)
    edge = np.minimum(np.minimum(u, 1 - u), np.minimum(v, 1 - v))
    dirt = (1.0 - smoothstep(0.02, 0.2, edge)) * noise.fbm(u, v, 12, 12, 4, salt=131)
    color = mix(color, rgb(112, 100, 78), dirt * 0.8)
    alpha = np.maximum(alpha, dirt)
    height = 0.5 + noise.fbm(u, v, 3, 3, 3, salt=132) * 0.06
    rough = 0.08 + dirt * 0.7
    if mode == "broken":
        dx, dy = u - 0.46, v - 0.52
        ang = np.arctan2(dy, dx) / TAU + 0.5
        jag = 0.2 + (noise.value(ang, ang * 0, 17, 1, 133) - 0.5) * 0.26
        d = np.sqrt(dx * dx + dy * dy)
        cracks = np.zeros((size, size), dtype=np.float32)
        for k in range(11):
            a = k / 11 * TAU + rng.uniform(-0.2, 0.2)
            x, y = 0.46 * size, 0.52 * size
            for _ in range(int(size * 0.45)):
                a += rng.uniform(-0.07, 0.07)
                x, y = x + math.cos(a), y + math.sin(a)
                if not (0 <= x < size and 0 <= y < size):
                    break
                stamp_disk(cracks, x, y, size / 700.0, 1.0)
        color = mix(color, rgb(226, 238, 244), cracks * 0.85)
        alpha = np.maximum(alpha, cracks)
        alpha = np.where(d < jag, 0.0, alpha)
        height -= cracks * 0.2
    name = {"dark": "glass", "lit": "glass_lit", "broken": "glass_broken"}[mode]
    return finalize_texture(name, color, height, rough, 2.0, alpha)


# ============================================================
# 13) معدن الدبابة (v=1 هو الأسفل)
# ============================================================
def texture_tank(size, noise, rng, number=None):
    u, v = uv_grid(size)
    cloud = noise.fbm(u, v, 5, 5, 5, salt=141)
    grain = noise.fbm(u, v, 64, 64, 3, salt=142, kind="value")
    color = mix(rgb(78, 90, 58), rgb(120, 126, 90), cloud) * (0.92 + grain * 0.16)[..., None]
    height = 0.5 + grain * 0.06
    rough = 0.62 + grain * 0.12
    scratches = draw_cracks(size, rng, 30, 50, 0.8, spread=0.12, branch=0.01)
    color = mix(color, rgb(160, 160, 154), scratches * 0.75)
    height -= scratches * 0.1
    rough -= scratches * 0.25
    rust_n = noise.fbm(u, v, 16, 16, 5, salt=143)
    edge = np.minimum(np.abs(wrap_delta(u)), np.abs(wrap_delta(v)))
    rust = smoothstep(0.52, 0.68, rust_n + (1.0 - smoothstep(0.0, 0.12, edge)) * 0.18)
    for i in range(8):
        for px, py in ((i / 8 + 0.06, 0.05), (i / 8 + 0.06, 0.95)):
            head = dot_shape(u, v, px, py, 0.017)
            halo = dot_shape(u, v, px, py + 0.012, 0.032) * (1 - head)
            rust = np.maximum(rust, halo * 0.8)
            color = mix(color, rgb(96, 100, 76), head)
            height += head * 0.3
    color = mix(color, mix(rgb(92, 48, 24), rgb(150, 86, 40), grain), rust * 0.85)
    rough = np.maximum(rough, rust * 0.92)
    mud = smoothstep(0.55, 0.95, v + (noise.fbm(u, v, 10, 10, 4, salt=144) - 0.5) * 0.6)
    color = mix(color, rgb(130, 108, 76), mud * 0.75)
    height += mud * grain * 0.15
    name = "tank"
    if number is not None:
        digits = text_mask(size, str(number), 0.32, 0.36, 0.28)
        color = mix(color, rgb(206, 204, 192), digits * (rust_n < 0.6) * 0.9)
        name = "tank_number"
    return finalize_texture(name, color, height, rough, 4.0)


# ============================================================
# 14) أكياس الرمل (خيش)
# ============================================================
def texture_sandbag(size, noise, rng):
    u, v = uv_grid(size)
    jitter = noise.fbm(u, v, 12, 12, 3, salt=151) * 1.4
    wx = np.sin((u * 56 + jitter) * TAU)
    wy = np.sin((v * 56 + jitter) * TAU)
    weave = np.maximum(wx, wy)
    cloud = noise.fbm(u, v, 5, 5, 5, salt=152)
    color = mix(rgb(126, 106, 72), rgb(177, 156, 112), cloud) * (0.8 + weave * 0.2)[..., None]
    seam = 1.0 - smoothstep(0.006, 0.016, np.abs(v - 0.5))
    stitch = seam * (np.sin((u * 30 + v * 8) * TAU) > 0.3)
    color = mix(color, color * 0.62, seam)
    color = mix(color, rgb(78, 62, 40), stitch)
    spill = smoothstep(0.62, 0.72, noise.fbm(u, v, 8, 8, 4, salt=153)) * smoothstep(0.45, 0.75, v)
    color = mix(color, rgb(150, 118, 78), spill * 0.85)
    height = 0.4 + weave * 0.18 + cloud * 0.15 - seam * 0.2 + stitch * 0.15
    rough = 0.96 - weave * 0.03
    return finalize_texture("sandbag", color, height, rough, 4.5)


# ============================================================
# 15) براميل معدنية
# ============================================================
def texture_barrel(size, noise, rng, paint=(150, 52, 40), name="barrel_red"):
    u, v = uv_grid(size)
    cloud = noise.fbm(u, v, 6, 6, 5, salt=161)
    grain = noise.fbm(u, v, 48, 48, 3, salt=162, kind="value")
    color = rgb(*paint) * (0.78 + cloud * 0.42)[..., None]
    height = 0.4 + grain * 0.05
    rough = 0.45 + grain * 0.2
    for ring_v in (0.04, 0.33, 0.66, 0.96):
        ring = 1.0 - smoothstep(0.008, 0.028, np.abs(v - ring_v))
        height += ring * 0.4
        color = mix(color, clamp01(color * 1.25), ring * 0.6)
    scratches = draw_cracks(size, rng, 28, 55, 0.7, spread=0.1, branch=0.0)
    color = mix(color, rgb(166, 160, 152), scratches * 0.7)
    rust_n = noise.fbm(u, v, 14, 14, 5, salt=163)
    rust = smoothstep(0.55, 0.68, rust_n + smoothstep(0.6, 1.0, v) * 0.28)
    color = mix(color, mix(rgb(82, 40, 20), rgb(148, 82, 36), grain), rust)
    rough = np.maximum(rough, rust * 0.93)
    height += rust * grain * 0.08
    return finalize_texture(name, color, height, rough, 4.0)


# ============================================================
# 16) سقف البيوت: قرميد وصاج مموج
# ============================================================
def texture_roof_tiles(size, noise, rng):
    u, v = uv_grid(size)
    rows, cols = 8, 8
    row = np.floor(v * rows).astype(np.int64) % rows
    x = u * cols + (row % 2) * 0.5
    col = np.floor(x).astype(np.int64) % cols
    lu, lv = x % 1.0, (v * rows) % 1.0
    curve = np.sin(lu * math.pi)
    tone = rng.uniform(0.78, 1.18, (rows, cols)).astype(np.float32)[row, col]
    grain = noise.fbm(u, v, 40, 40, 4, salt=171)
    color = rgb(156, 78, 52) * (tone * (0.72 + curve * 0.3) * (0.8 + grain * 0.4))[..., None]
    lip = smoothstep(0.86, 0.99, lv + (grain - 0.5) * 0.1)
    color = mix(color, rgb(48, 28, 22), lip * 0.8)
    moss = smoothstep(0.62, 0.74, noise.fbm(u, v, 7, 7, 5, salt=172))
    color = mix(color, rgb(84, 82, 52), moss * 0.6)
    height = curve * 0.4 + lv * 0.4 - lip * 0.25 + grain * 0.1
    rough = 0.82 + grain * 0.12
    return finalize_texture("roof_tiles", color, height, rough, 6.0)


def texture_roof_sheet(size, noise, rng):
    u, v = uv_grid(size)
    wave = 0.5 + 0.5 * np.sin(u * TAU * 16)
    cloud = noise.fbm(u, v, 6, 6, 5, salt=173)
    color = mix(rgb(112, 118, 122), rgb(162, 166, 166), cloud) * (0.72 + wave * 0.34)[..., None]
    rust_n = noise.fbm(u, v, 10, 6, 5, salt=174)
    edge = 1.0 - smoothstep(0.0, 0.14, np.abs(wrap_delta(v)))
    rust = smoothstep(0.55, 0.69, rust_n + edge * 0.22)
    color = mix(color, mix(rgb(94, 48, 26), rgb(148, 88, 44), cloud), rust * 0.9)
    height = wave * 0.7 + rust * rust_n * 0.1
    rough = 0.4 + rust * 0.52
    for i in range(16):
        head = dot_shape(u, v, (i + 0.25) / 16, 0.06, 0.008)
        color = mix(color, rgb(70, 70, 72), head)
        height += head * 0.2
    return finalize_texture("roof_sheet", color, height, rough, 6.0)


# ============================================================
# سحاب السماء (ألفا = كثافة السحاب)
# ============================================================
def texture_clouds(size, noise, rng):
    u, v = uv_grid(size)
    wu = u + (noise.fbm(u, v, 4, 4, 4, salt=181) - 0.5) * 0.25
    density = noise.fbm(wu, v, 4, 4, 6, salt=182, gain=0.55)
    alpha = smoothstep(0.48, 0.72, density)
    color = mix(rgb(255, 250, 242), rgb(178, 188, 204), smoothstep(0.6, 0.8, density))
    return finalize_texture("clouds", color, density, np.ones_like(u), 1.0, alpha)


# ============================================================
# مكتبة الخامات: توليد ورفع إلى كرت الشاشة
# ============================================================
class TextureLibrary:
    def __init__(self, seed=2024):
        self.seed = seed
        self.noise = Noise(seed)
        self.ids = {}  # الاسم -> (رقم خامة اللون، رقم خامة النورمال)

    def recipes(self):
        n = self.noise
        items = [texture_wood, texture_bark, texture_leaves, texture_asphalt, texture_concrete,
                 texture_brick, texture_painted_wall, texture_gun_metal, texture_gun_plastic,
                 texture_belt, texture_skin, texture_ground, texture_tank, texture_sandbag,
                 texture_barrel, texture_roof_tiles, texture_roof_sheet, texture_clouds]
        jobs = [lambda s, r, f=f: f(s, n, r) for f in items]
        jobs.append(lambda s, r: texture_asphalt(s, n, r, markings=True))
        jobs.append(lambda s, r: texture_wood(s, n, r, crate=False)._replace_name("wood_plain"))
        jobs += [lambda s, r, p=p: texture_camo(s, n, r, p) for p in CAMO_PALETTES]
        jobs += [lambda s, r, m=m: texture_glass(s, n, r, m) for m in ("dark", "lit", "broken")]
        jobs.append(lambda s, r: texture_skin(s, n, r, face=True, name="face"))
        jobs.append(lambda s, r: texture_tank(s, n, r, number=217))
        jobs.append(lambda s, r: texture_painted_wall(s, n, r, (150, 168, 170), "wall_blue"))
        jobs.append(lambda s, r: texture_painted_wall(s, n, r, (188, 142, 120), "wall_pink"))
        jobs.append(lambda s, r: texture_barrel(s, n, r, (52, 82, 112), "barrel_blue"))
        return jobs

    def build_steps(self, size):
        # مولد يعيد نسبة التقدم لعرض شاشة التحميل
        self.release()
        self.noise.cache.clear()
        jobs = self.recipes()
        for i, job in enumerate(jobs):
            data = job(size, np.random.default_rng([self.seed, i]))
            self.ids[data.name] = (self.upload(data.albedo), self.upload(data.normal_rough))
            yield (i + 1) / len(jobs)

    def upload(self, pixels):
        tex = glGenTextures(1)
        glBindTexture(GL_TEXTURE_2D, tex)
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1)
        h, w = pixels.shape[:2]
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, pixels)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
        glGenerateMipmap(GL_TEXTURE_2D)
        return tex

    def bind(self, name):
        albedo, normal = self.ids[name]
        glActiveTexture(GL_TEXTURE0)
        glBindTexture(GL_TEXTURE_2D, albedo)
        glActiveTexture(GL_TEXTURE1)
        glBindTexture(GL_TEXTURE_2D, normal)

    def release(self):
        for pair in self.ids.values():
            glDeleteTextures(2, list(pair))
        self.ids.clear()

# ============================================================
# إكمال TextureData: نسخة من الخامة باسم مختلف
# ============================================================
def _texture_replace_name(self, name):
    return TextureData(name, self.albedo, self.normal_rough)


TextureData._replace_name = _texture_replace_name


# ============================================================
# رياضيات المتجهات والمصفوفات
# ============================================================
def vec3(x=0.0, y=0.0, z=0.0):
    return np.array([x, y, z], dtype=np.float32)


def normalize(v):
    length = float(np.linalg.norm(v))
    if length < 1e-8:
        return np.zeros_like(v)
    return v / length


def mat_identity():
    return np.identity(4, dtype=np.float32)


def mat_translate(x, y, z):
    m = mat_identity()
    m[0, 3], m[1, 3], m[2, 3] = x, y, z
    return m


def mat_scale(x, y, z):
    return np.diag(np.array([x, y, z, 1.0], dtype=np.float32))


def mat_rot_x(a):
    c, s = math.cos(a), math.sin(a)
    m = mat_identity()
    m[1, 1], m[1, 2], m[2, 1], m[2, 2] = c, -s, s, c
    return m


def mat_rot_y(a):
    c, s = math.cos(a), math.sin(a)
    m = mat_identity()
    m[0, 0], m[0, 2], m[2, 0], m[2, 2] = c, s, -s, c
    return m


def mat_rot_z(a):
    c, s = math.cos(a), math.sin(a)
    m = mat_identity()
    m[0, 0], m[0, 1], m[1, 0], m[1, 1] = c, -s, s, c
    return m


def mat_chain(*matrices):
    result = mat_identity()
    for m in matrices:
        result = result @ m
    return result


def mat_perspective(fov_deg, aspect, near, far):
    f = 1.0 / math.tan(math.radians(fov_deg) * 0.5)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = f / aspect
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = 2.0 * far * near / (near - far)
    m[3, 2] = -1.0
    return m


def mat_ortho(left, right, bottom, top, near, far):
    m = mat_identity()
    m[0, 0] = 2.0 / (right - left)
    m[1, 1] = 2.0 / (top - bottom)
    m[2, 2] = -2.0 / (far - near)
    m[0, 3] = -(right + left) / (right - left)
    m[1, 3] = -(top + bottom) / (top - bottom)
    m[2, 3] = -(far + near) / (far - near)
    return m


def mat_look_at(eye, target, up=(0.0, 1.0, 0.0)):
    f = normalize(np.asarray(target, np.float32) - np.asarray(eye, np.float32))
    s = normalize(np.cross(f, np.asarray(up, np.float32)))
    u = np.cross(s, f)
    m = mat_identity()
    m[0, :3], m[1, :3], m[2, :3] = s, u, -f
    m[0, 3] = -float(np.dot(s, eye))
    m[1, 3] = -float(np.dot(u, eye))
    m[2, 3] = float(np.dot(f, eye))
    return m


class Frustum:
    # مستويات مجال الرؤية لإخفاء ما خارج الكاميرا
    def __init__(self, view_proj):
        rows = view_proj
        planes = []
        for axis in range(3):
            planes.append(rows[3] + rows[axis])
            planes.append(rows[3] - rows[axis])
        self.planes = np.array([p / np.linalg.norm(p[:3]) for p in planes], dtype=np.float32)

    def sphere_visible(self, center, radius):
        dist = self.planes[:, :3] @ center + self.planes[:, 3]
        return bool(np.all(dist > -radius))


# ============================================================
# الشيدرز GLSL
# ============================================================
SCENE_VS = """
#version 330 core
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aNormal;
layout(location=2) in vec2 aUV;
layout(location=3) in mat4 iModel;
layout(location=7) in vec4 iTint;
uniform mat4 uModel;
uniform mat4 uViewProj;
uniform mat4 uLightVP;
uniform vec4 uTint;
uniform int uInstanced;
uniform float uTime;
uniform float uSway;
uniform float uFlag;
out vec3 vWorld;
out vec3 vNormal;
out vec2 vUV;
out vec4 vTint;
out vec4 vLightPos;
void main() {
    mat4 model = uInstanced == 1 ? uModel * iModel : uModel;
    vec3 pos = aPos;
    vec3 nrm = aNormal;
    if (uFlag > 0.5) {
        float w = aUV.x;
        float phase = aPos.x * 3.2 - uTime * 6.0 + aPos.y * 1.3;
        pos.z += sin(phase) * 0.22 * w;
        pos.y += sin(phase * 0.7) * 0.06 * w;
        nrm = normalize(vec3(-cos(phase) * 0.7 * w, 0.0, 1.0) * sign(aNormal.z + 0.001));
    }
    vec4 world = model * vec4(pos, 1.0);
    if (uSway > 0.0) {
        float s = sin(uTime * 1.6 + world.x * 0.7 + world.z * 0.9);
        world.x += s * uSway * (1.0 - aUV.y);
        world.z += cos(uTime * 1.3 + world.x) * uSway * 0.6 * (1.0 - aUV.y);
    }
    vWorld = world.xyz;
    mat3 nm = transpose(inverse(mat3(model)));
    vNormal = normalize(nm * nrm);
    vUV = aUV;
    vTint = uInstanced == 1 ? uTint * iTint : uTint;
    vLightPos = uLightVP * world;
    gl_Position = uViewProj * world;
}
"""

SCENE_FS = """
#version 330 core
in vec3 vWorld;
in vec3 vNormal;
in vec2 vUV;
in vec4 vTint;
in vec4 vLightPos;
out vec4 FragColor;
uniform sampler2D uAlbedo;
uniform sampler2D uNormalRough;
uniform sampler2DShadow uShadow;
uniform sampler2D uClouds;
uniform vec3 uCamPos;
uniform vec3 uSunDir;
uniform vec3 uSunColor;
uniform vec3 uSkyColor;
uniform vec3 uGroundColor;
uniform vec3 uFogColor;
uniform float uFogDensity;
uniform float uTime;
uniform float uMetal;
uniform float uEmissive;
uniform float uBump;
uniform vec2 uUVScale;
uniform int uShadowOn;
uniform float uShadowTexel;
uniform int uLightCount;
uniform vec3 uLightPos[4];
uniform vec3 uLightColor[4];

vec3 perturb(vec3 N, vec3 p, vec2 uv, vec3 mapN) {
    vec3 dp1 = dFdx(p), dp2 = dFdy(p);
    vec2 d1 = dFdx(uv), d2 = dFdy(uv);
    vec3 dp2perp = cross(dp2, N);
    vec3 dp1perp = cross(N, dp1);
    vec3 T = dp2perp * d1.x + dp1perp * d2.x;
    vec3 B = dp2perp * d1.y + dp1perp * d2.y;
    float len = max(dot(T, T), dot(B, B));
    if (len < 1e-12) return N;
    float inv = inversesqrt(len);
    return normalize(mat3(T * inv, B * inv, N) * mapN);
}

float shadowFactor(float ndl) {
    if (uShadowOn == 0) return 1.0;
    vec3 p = vLightPos.xyz / vLightPos.w * 0.5 + 0.5;
    if (p.x < 0.0 || p.x > 1.0 || p.y < 0.0 || p.y > 1.0 || p.z > 1.0) return 1.0;
    float bias = max(0.0025 * (1.0 - ndl), 0.0006);
    float sum = 0.0;
    for (int x = -2; x <= 2; x++)
        for (int y = -2; y <= 2; y++)
            sum += texture(uShadow, vec3(p.xy + vec2(x, y) * uShadowTexel, p.z - bias));
    return sum / 25.0;
}

void main() {
    vec2 uv = vUV * uUVScale;
    vec4 tex = texture(uAlbedo, uv);
    float alpha = tex.a * vTint.a;
    if (alpha < 0.08) discard;
    vec4 nr = texture(uNormalRough, uv);
    vec3 V = normalize(uCamPos - vWorld);
    vec3 N = normalize(vNormal);
    if (!gl_FrontFacing) N = -N;
    vec3 mapN = nr.xyz * 2.0 - 1.0;
    mapN.xy *= uBump;
    N = perturb(N, vWorld, uv, normalize(mapN));
    float rough = clamp(nr.a, 0.06, 1.0);
    vec3 albedo = pow(tex.rgb * vTint.rgb, vec3(2.2));
    float ndl = max(dot(N, uSunDir), 0.0);
    float cloud = texture(uClouds, vWorld.xz * 0.006 + vec2(uTime * 0.004, 0.0)).a;
    float sun = shadowFactor(ndl) * (1.0 - cloud * 0.35);
    vec3 H = normalize(uSunDir + V);
    float power = mix(180.0, 4.0, rough);
    float spec = pow(max(dot(N, H), 0.0), power) * (1.0 - rough) * (power + 8.0) / 25.0;
    vec3 specColor = mix(vec3(0.04), albedo, uMetal);
    float fres = pow(1.0 - max(dot(N, V), 0.0), 5.0) * (1.0 - rough);
    vec3 hemi = mix(uGroundColor, uSkyColor, N.y * 0.5 + 0.5);
    vec3 color = albedo * (hemi + uSunColor * ndl * sun) * (1.0 - uMetal * 0.5);
    color += uSunColor * specColor * spec * ndl * sun;
    color += uSkyColor * (specColor * uMetal * 0.7 + fres * 0.25);
    for (int i = 0; i < uLightCount; i++) {
        vec3 L = uLightPos[i] - vWorld;
        float d = length(L);
        float att = 1.0 / (1.0 + 0.25 * d * d);
        color += albedo * uLightColor[i] * max(dot(N, L / max(d, 0.001)), 0.0) * att;
    }
    color += albedo * uEmissive;
    float dist = length(uCamPos - vWorld);
    float fog = 1.0 - exp(-pow(dist * uFogDensity, 2.0));
    color = color / (color + vec3(0.85)) * 1.55;
    color = pow(color, vec3(1.0 / 2.2));
    FragColor = vec4(mix(color, uFogColor, clamp(fog, 0.0, 1.0)), alpha);
}
"""

SHADOW_FS = """
#version 330 core
in vec2 vUV;
in vec4 vTint;
uniform sampler2D uAlbedo;
uniform vec2 uUVScale;
void main() {
    if (texture(uAlbedo, vUV * uUVScale).a * vTint.a < 0.4) discard;
}
"""

SKY_VS = """
#version 330 core
out vec2 vNdc;
void main() {
    vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2) * 2.0 - 1.0;
    vNdc = p;
    gl_Position = vec4(p, 0.9999, 1.0);
}
"""

SKY_FS = """
#version 330 core
in vec2 vNdc;
out vec4 FragColor;
uniform mat4 uInvViewProj;
uniform vec3 uCamPos;
uniform vec3 uSunDir;
uniform vec3 uZenith;
uniform vec3 uFogColor;
uniform sampler2D uClouds;
uniform float uTime;
void main() {
    vec4 far = uInvViewProj * vec4(vNdc, 1.0, 1.0);
    vec3 dir = normalize(far.xyz / far.w - uCamPos);
    float h = clamp(dir.y, 0.0, 1.0);
    vec3 color = mix(uFogColor, uZenith, pow(h, 0.55));
    float s = max(dot(dir, uSunDir), 0.0);
    color += vec3(1.0, 0.82, 0.55) * pow(s, 24.0) * 0.28;
    color = mix(color, vec3(1.0, 0.97, 0.86), smoothstep(0.99935, 0.99965, s));
    if (dir.y > 0.01) {
        vec2 uv = dir.xz / (dir.y + 0.18) * 0.22 + vec2(uTime * 0.0035, uTime * 0.001);
        vec4 c = texture(uClouds, uv);
        color = mix(color, c.rgb, c.a * smoothstep(0.02, 0.25, dir.y) * 0.9);
    }
    FragColor = vec4(color, 1.0);
}
"""

PARTICLE_VS = """
#version 330 core
layout(location=0) in vec3 aPos;
layout(location=1) in vec4 aColor;
layout(location=2) in float aSize;
uniform mat4 uViewProj;
uniform float uPointScale;
out vec4 vColor;
void main() {
    gl_Position = uViewProj * vec4(aPos, 1.0);
    gl_PointSize = clamp(aSize * uPointScale / max(gl_Position.w, 0.1), 1.0, 512.0);
    vColor = aColor;
}
"""

PARTICLE_FS = """
#version 330 core
in vec4 vColor;
out vec4 FragColor;
void main() {
    vec2 d = gl_PointCoord - 0.5;
    float r = length(d) * 2.0;
    float a = (1.0 - smoothstep(0.25, 1.0, r)) * vColor.a;
    if (a < 0.01) discard;
    FragColor = vec4(vColor.rgb, a);
}
"""

UI_VS = """
#version 330 core
layout(location=0) in vec2 aPos;
layout(location=1) in vec2 aUV;
layout(location=2) in vec4 aColor;
uniform vec2 uScreen;
out vec2 vUV;
out vec4 vColor;
void main() {
    vec2 p = aPos / uScreen * 2.0 - 1.0;
    gl_Position = vec4(p.x, -p.y, 0.0, 1.0);
    vUV = aUV;
    vColor = aColor;
}
"""

UI_FS = """
#version 330 core
in vec2 vUV;
in vec4 vColor;
out vec4 FragColor;
uniform sampler2D uTex;
uniform int uUseTex;
void main() {
    FragColor = uUseTex == 1 ? texture(uTex, vUV) * vColor : vColor;
}
"""


# ============================================================
# برنامج الشيدر
# ============================================================
class ShaderProgram:
    def __init__(self, vertex_src, fragment_src):
        # ربط يدوي بدون validate حتى لا يفشل على بعض الكروت
        vs = gl_shaders.compileShader(vertex_src, GL_VERTEX_SHADER)
        fs = gl_shaders.compileShader(fragment_src, GL_FRAGMENT_SHADER)
        self.id = glCreateProgram()
        glAttachShader(self.id, vs)
        glAttachShader(self.id, fs)
        glLinkProgram(self.id)
        if not glGetProgramiv(self.id, GL_LINK_STATUS):
            raise RuntimeError(glGetProgramInfoLog(self.id))
        glDeleteShader(vs)
        glDeleteShader(fs)
        self.locations = {}

    def use(self):
        glUseProgram(self.id)

    def loc(self, name):
        if name not in self.locations:
            self.locations[name] = glGetUniformLocation(self.id, name)
        return self.locations[name]

    def int(self, name, value):
        glUniform1i(self.loc(name), value)

    def float(self, name, value):
        glUniform1f(self.loc(name), value)

    def vec2(self, name, x, y):
        glUniform2f(self.loc(name), x, y)

    def vec3(self, name, v):
        glUniform3f(self.loc(name), v[0], v[1], v[2])

    def vec4(self, name, v):
        glUniform4f(self.loc(name), v[0], v[1], v[2], v[3])

    def mat4(self, name, m):
        glUniformMatrix4fv(self.loc(name), 1, GL_TRUE, m)


# ============================================================
# الشبكة ثلاثية الأبعاد على كرت الشاشة (VBO + VAO)
# ============================================================
class Mesh:
    STRIDE = 8 * 4  # موضع 3 + نورمال 3 + إحداثي خامة 2

    def __init__(self, vertices):
        data = np.ascontiguousarray(vertices, dtype=np.float32).reshape(-1, 8)
        self.count = len(data)
        self.instances = 0
        self.instance_vbo = None
        self.radius = float(np.max(np.linalg.norm(data[:, :3], axis=1))) if self.count else 0.0
        self.vao = glGenVertexArrays(1)
        self.vbo = glGenBuffers(1)
        glBindVertexArray(self.vao)
        glBindBuffer(GL_ARRAY_BUFFER, self.vbo)
        glBufferData(GL_ARRAY_BUFFER, data.nbytes, data, GL_STATIC_DRAW)
        for location, size, offset in ((0, 3, 0), (1, 3, 12), (2, 2, 24)):
            glEnableVertexAttribArray(location)
            glVertexAttribPointer(location, size, GL_FLOAT, GL_FALSE, self.STRIDE, ctypes.c_void_p(offset))
        glBindVertexArray(0)

    def set_instances(self, matrices, tints=None):
        # رسم مجمع للأوراق والعشب وغيرها
        self.instances = len(matrices)
        if not self.instances:
            return
        data = np.ones((self.instances, 20), dtype=np.float32)
        data[:, :16] = np.array([m.T.reshape(16) for m in matrices], dtype=np.float32)
        if tints is not None:
            data[:, 16:] = np.asarray(tints, dtype=np.float32)
        glBindVertexArray(self.vao)
        if self.instance_vbo is None:
            self.instance_vbo = glGenBuffers(1)
        glBindBuffer(GL_ARRAY_BUFFER, self.instance_vbo)
        glBufferData(GL_ARRAY_BUFFER, data.nbytes, data, GL_STATIC_DRAW)
        for i in range(5):
            glEnableVertexAttribArray(3 + i)
            glVertexAttribPointer(3 + i, 4, GL_FLOAT, GL_FALSE, 80, ctypes.c_void_p(i * 16))
            glVertexAttribDivisor(3 + i, 1)
        glBindVertexArray(0)

    def draw(self):
        glBindVertexArray(self.vao)
        if self.instances:
            glDrawArraysInstanced(GL_TRIANGLES, 0, self.count, self.instances)
        else:
            glDrawArrays(GL_TRIANGLES, 0, self.count)

    def release(self):
        glDeleteVertexArrays(1, [self.vao])
        glDeleteBuffers(1, [self.vbo])
        if self.instance_vbo is not None:
            glDeleteBuffers(1, [self.instance_vbo])


# ============================================================
# خريطة ظل الشمس
# ============================================================
class ShadowMap:
    def __init__(self, size):
        self.size = size
        self.fbo = None
        self.texture = glGenTextures(1)
        real = max(size, 1)
        glBindTexture(GL_TEXTURE_2D, self.texture)
        glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT24, real, real, 0,
                     GL_DEPTH_COMPONENT, GL_FLOAT, None)
        for key, val in ((GL_TEXTURE_MIN_FILTER, GL_LINEAR), (GL_TEXTURE_MAG_FILTER, GL_LINEAR),
                         (GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE), (GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE),
                         (GL_TEXTURE_COMPARE_MODE, GL_COMPARE_REF_TO_TEXTURE),
                         (GL_TEXTURE_COMPARE_FUNC, GL_LEQUAL)):
            glTexParameteri(GL_TEXTURE_2D, key, val)
        if size > 0:
            self.fbo = glGenFramebuffers(1)
            glBindFramebuffer(GL_FRAMEBUFFER, self.fbo)
            glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, self.texture, 0)
            glDrawBuffer(GL_NONE)
            glReadBuffer(GL_NONE)
            if glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE:
                self.size = 0
            glBindFramebuffer(GL_FRAMEBUFFER, 0)

    def light_matrix(self, center, sun_dir, extent=42.0):
        # تثبيت المركز على شبكة لتقليل ارتعاش الظل
        step = extent * 2.0 / max(self.size, 1) * 4.0
        snapped = vec3(round(float(center[0]) / step) * step, 0.0, round(float(center[2]) / step) * step)
        eye = snapped + sun_dir * 80.0
        return mat_ortho(-extent, extent, -extent, extent, 1.0, 180.0) @ mat_look_at(eye, snapped)

    def release(self):
        glDeleteTextures(1, [self.texture])
        if self.fbo is not None:
            glDeleteFramebuffers(1, [self.fbo])

# ============================================================
# المواد والموديلات
# ============================================================
@dataclass(frozen=True)
class Material:
    tex: str
    tint: tuple = (1.0, 1.0, 1.0, 1.0)
    metal: float = 0.0
    emissive: float = 0.0
    uv_scale: tuple = (1.0, 1.0)
    bump: float = 1.0


class Model:
    def __init__(self, parts):
        self.parts = parts  # قائمة (Mesh, Material)
        self.radius = max((mesh.radius for mesh, _ in parts), default=0.0)

    def release(self):
        for mesh, _ in self.parts:
            mesh.release()


# ============================================================
# باني الهندسة: يجمع المثلثات حسب المادة
# ============================================================
class MeshBuilder:
    def __init__(self):
        self.groups = {}

    def add(self, material, pos, nrm, uv, matrix=None):
        pos = np.asarray(pos, np.float32).reshape(-1, 3)
        nrm = np.asarray(nrm, np.float32).reshape(-1, 3)
        uv = np.asarray(uv, np.float32).reshape(-1, 2)
        if matrix is not None:
            pos = pos @ matrix[:3, :3].T + matrix[:3, 3]
            nrm = nrm @ np.linalg.inv(matrix[:3, :3])
        nrm = nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-8)
        data = np.hstack([pos, nrm, uv]).astype(np.float32).reshape(-1, 3, 8)
        # تصحيح اتجاه المثلثات ليكون وجهها نحو النورمال
        face = np.cross(data[:, 1, :3] - data[:, 0, :3], data[:, 2, :3] - data[:, 0, :3])
        flip = np.sum(face * data[:, :, 3:6].sum(axis=1), axis=1) < 0
        data[flip] = data[flip][:, [0, 2, 1], :]
        self.groups.setdefault(material, []).append(data.reshape(-1, 8))

    def quad(self, material, p0, p1, p2, p3, uv_rect=(0, 0, 1, 1), matrix=None):
        # النقاط: أعلى يسار، أعلى يمين، أسفل يمين، أسفل يسار
        pts = [np.asarray(p, np.float32) for p in (p0, p1, p2, p3)]
        n = normalize(np.cross(pts[3] - pts[0], pts[1] - pts[0]))
        u0, v0, u1, v1 = uv_rect
        uvs = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
        order = (0, 3, 2, 0, 2, 1)
        self.add(material, [pts[i] for i in order], [n] * 6, [uvs[i] for i in order], matrix)

    def box(self, material, center, size, matrix=None, uv_per_meter=1.0):
        cx, cy, cz = center
        hx, hy, hz = size[0] / 2, size[1] / 2, size[2] / 2
        faces = (
            ((0, 0, 1), (1, 0, 0), (0, 1, 0)), ((0, 0, -1), (-1, 0, 0), (0, 1, 0)),
            ((1, 0, 0), (0, 0, -1), (0, 1, 0)), ((-1, 0, 0), (0, 0, 1), (0, 1, 0)),
            ((0, 1, 0), (1, 0, 0), (0, 0, -1)), ((0, -1, 0), (1, 0, 0), (0, 0, 1)))
        half = np.array([hx, hy, hz], np.float32)
        c = np.array([cx, cy, cz], np.float32)
        for n, right, up in faces:
            n, right, up = (np.array(a, np.float32) for a in (n, right, up))
            o = c + n * half
            r, t = right * half, up * half
            w = 2 * float(np.abs(r).sum()) * uv_per_meter
            h = 2 * float(np.abs(t).sum()) * uv_per_meter
            self.quad(material, o - r + t, o + r + t, o + r - t, o - r - t, (0, 0, w, h), matrix)

    def grid(self, material, points, normals, uvs, matrix=None):
        rows, cols = points.shape[0], points.shape[1]
        r, c = np.meshgrid(np.arange(rows - 1), np.arange(cols - 1), indexing="ij")
        r, c = r.ravel(), c.ravel()
        ri = np.stack([r, r + 1, r + 1, r, r + 1, r], axis=1).ravel()
        ci = np.stack([c, c, c + 1, c, c + 1, c + 1], axis=1).ravel()
        self.add(material, points[ri, ci], normals[ri, ci], uvs[ri, ci], matrix)

    def superellipsoid(self, material, center, half, e1=1.0, e2=1.0, seg=16, rings=10, matrix=None):
        # e قريبة من 0 = صندوق مستدير الحواف، e = 1 = كرة
        lat = np.linspace(math.pi / 2, -math.pi / 2, rings + 1)
        lon = np.linspace(-math.pi, math.pi, seg + 1)
        lo, la = np.meshgrid(lon, lat)

        def sp(value, e):
            return np.sign(value) * np.abs(value) ** e

        cl, sl = np.cos(la), np.sin(la)
        co, so = np.cos(lo), np.sin(lo)
        unit = np.stack([sp(cl, e1) * sp(so, e2), sp(sl, e1), sp(cl, e1) * sp(co, e2)], axis=-1)
        points = unit * np.array(half) + np.array(center)
        normals = np.stack([sp(cl, 2 - e1) * sp(so, 2 - e2), sp(sl, 2 - e1),
                            sp(cl, 2 - e1) * sp(co, 2 - e2)], axis=-1) / np.array(half)
        uvs = np.stack([(lo + math.pi) / TAU, 0.5 - la / math.pi], axis=-1)
        self.grid(material, points, normals, uvs, matrix)

    def loft(self, material, rings, seg=14, matrix=None, squareness=1.0, caps=True):
        # rings: (y, نصف قطر x, نصف قطر z, إزاحة x, إزاحة z) من الأعلى للأسفل
        theta = np.linspace(-math.pi, math.pi, seg + 1)
        s, c = np.sin(theta), np.cos(theta)
        s = np.sign(s) * np.abs(s) ** squareness
        c = np.sign(c) * np.abs(c) ** squareness
        points = np.array([np.stack([cx + s * rx, np.full_like(s, y), cz + c * rz], axis=-1)
                           for y, rx, rz, cx, cz in rings], np.float32)
        d_ring = np.gradient(points, axis=0)
        d_seg = np.gradient(points, axis=1)
        normals = np.cross(d_seg, d_ring)
        centers = np.array([[r[3], r[0], r[4]] for r in rings], np.float32)[:, None, :]
        outward = points - centers
        outward[..., 1] = 0
        sign = np.where(np.sum(normals * outward, axis=-1, keepdims=True) < 0, -1.0, 1.0)
        normals = normals * sign
        vs = np.linspace(0, 1, len(rings))
        uu, vv = np.meshgrid((theta + math.pi) / TAU, vs)
        self.grid(material, points, normals, np.stack([uu, vv], axis=-1), matrix)
        if caps:
            for index, direction in ((0, 1.0), (len(rings) - 1, -1.0)):
                mid = centers[index, 0]
                for i in range(seg):
                    tri = [mid, points[index, i], points[index, i + 1]]
                    self.add(material, tri, [(0, direction, 0)] * 3,
                             [(0.5, 0.5), (0, 0), (1, 0)], matrix)

    def tube(self, material, start, end, r0, r1=None, seg=12, matrix=None, caps=True):
        # أسطوانة أو مخروط ناقص بين نقطتين
        r1 = r0 if r1 is None else r1
        a, b = np.array(start, np.float32), np.array(end, np.float32)
        axis = normalize(b - a)
        helper = vec3(1, 0, 0) if abs(axis[1]) > 0.9 else vec3(0, 1, 0)
        side = normalize(np.cross(axis, helper))
        other = np.cross(axis, side)
        theta = np.linspace(0, TAU, seg + 1)
        radial = np.cos(theta)[:, None] * side + np.sin(theta)[:, None] * other
        length = float(np.linalg.norm(b - a))
        points = np.stack([a + radial * r0, b + radial * r1])
        slope = (r0 - r1) / max(length, 1e-6)
        normals = np.stack([radial + axis * slope] * 2)
        uu, vv = np.meshgrid(np.linspace(0, 1, seg + 1), [0.0, length])
        self.grid(material, points, normals, np.stack([uu, vv], axis=-1), matrix)
        if caps:
            for mid, ring, n in ((a, points[0], -axis), (b, points[1], axis)):
                for i in range(seg):
                    self.add(material, [mid, ring[i], ring[i + 1]], [n] * 3,
                             [(0.5, 0.5), (0, 0), (1, 0)], matrix)

    def build(self):
        return Model([(Mesh(np.vstack(chunks)), mat) for mat, chunks in self.groups.items()])


# ============================================================
# موديل الإنسان: كل عضو شبكة مستقلة محورها عند المفصل
# (الأمام = +Z والأعلى = +Y)
# ============================================================
@dataclass
class Outfit:
    camo: str = "woodland"
    skin: tuple = (1.0, 1.0, 1.0, 1.0)
    vest: tuple = (0.72, 0.74, 0.62, 1.0)
    head: str = "helmet"  # helmet / cap / hair
    beard: bool = False
    glasses: bool = False
    scarf: bool = False
    height: float = 1.0
    width: float = 1.0


class HumanModel:
    THIGH = 0.45
    SHIN = 0.42
    UPPER_ARM = 0.30
    FOREARM = 0.27
    HIP_Y = 0.95

    def __init__(self, outfit):
        self.outfit = outfit
        self.cloth = Material("camo_" + outfit.camo, uv_scale=(1.6, 1.0))
        self.skin = Material("skin", outfit.skin)
        self.face = Material("face", outfit.skin)
        self.vest = Material("camo_" + outfit.camo, outfit.vest, bump=1.3)
        self.belt = Material("belt")
        self.black = Material("gun_plastic")
        self.metal = Material("gun_metal", metal=0.8)
        self.parts = {
            "pelvis": self.build_pelvis(), "torso": self.build_torso(), "head": self.build_head(),
            "upper_arm": self.build_upper_arm(), "forearm": self.build_forearm(),
            "hand_r": self.build_hand(1.0), "hand_l": self.build_hand(-1.0),
            "thigh": self.build_thigh(), "shin": self.build_shin(), "boot": self.build_boot(),
        }

    def build_pelvis(self):
        b, w = MeshBuilder(), self.outfit.width
        b.loft(self.cloth, [(0.12, .155 * w, .105, 0, 0), (0.04, .17 * w, .115, 0, 0),
                            (-0.05, .165 * w, .11, 0, -.005), (-0.11, .09 * w, .08, 0, 0)])
        b.loft(self.belt, [(0.125, .165 * w, .117, 0, 0), (0.065, .172 * w, .122, 0, 0)], seg=18)
        b.superellipsoid(self.metal, (0, .095, .122), (.035, .028, .012), .3, .3)
        # جراب المسدس ومخازن إضافية
        b.superellipsoid(self.black, (.19 * w, -.04, .01), (.035, .11, .06), .35, .35)
        b.box(self.metal, (.19 * w, .07, .0), (.03, .05, .045))
        for x in (-0.12, -0.05, 0.08):
            b.superellipsoid(self.vest, (x * w, .065, .14), (.03, .065, .025), .3, .3)
        return b.build()

    def build_torso(self):
        b, w = MeshBuilder(), self.outfit.width
        b.loft(self.cloth, [(0.62, .075, .065, 0, -.01), (0.57, .19 * w, .09, 0, -.01),
                            (0.50, .215 * w, .115, 0, 0), (0.38, .19 * w, .125, 0, .005),
                            (0.24, .16 * w, .11, 0, 0), (0.10, .155 * w, .105, 0, 0)], seg=18)
        # السترة الواقية وجيوبها
        b.loft(self.vest, [(0.54, .165 * w, .125, 0, 0), (0.42, .198 * w, .148, 0, .006),
                           (0.27, .175 * w, .14, 0, .004), (0.15, .17 * w, .128, 0, 0)],
               seg=18, squareness=0.7)
        for x in (-0.1, 0.0, 0.1):
            b.superellipsoid(self.vest, (x * w, .24, .145), (.042, .068, .028), .3, .3)
            b.box(self.belt, (x * w, .29, .175), (.07, .014, .006))
        b.superellipsoid(self.vest, (0, .41, .145), (.11, .05, .02), .25, .25)
        for x in (-0.11, 0.11):
            b.tube(self.belt, (x * w, .50, .12), (x * w, .585, -.02), .022)
        # حقيبة الظهر
        b.superellipsoid(self.vest, (0, .34, -.21), (.15 * w, .19, .085), .4, .4)
        b.superellipsoid(self.cloth, (0, .25, -.29), (.11, .085, .035), .35, .35)
        b.tube(self.black, (-.13, .56, -.2), (.13, .56, -.2), .05)
        # الياقة
        b.loft(self.cloth, [(0.66, .066, .064, 0, 0), (0.60, .082, .078, 0, 0)], caps=False)
        return b.build()

    def build_head(self):
        b, o = MeshBuilder(), self.outfit
        hair = Material("gun_plastic", (2.4, 1.7, 1.1, 1.0), bump=1.6)
        b.tube(self.skin, (0, 0, -.005), (0, .09, 0), .052, .048)
        b.loft(self.face, [(.255, .02, .025, 0, -.01), (.238, .066, .078, 0, -.008),
                           (.20, .086, .097, 0, -.004), (.155, .087, .096, 0, 0),
                           (.11, .082, .092, 0, .004), (.075, .066, .08, 0, .012),
                           (.045, .042, .052, 0, .03), (.032, .018, .022, 0, .042)], seg=20)
        # الأنف والأذنان والعينان
        b.loft(self.face, [(.165, .008, .008, 0, .095), (.125, .017, .022, 0, .1),
                           (.113, .012, .008, 0, .095)], seg=8)
        for side in (-1, 1):
            b.superellipsoid(self.skin, (side * .089, .14, -.008), (.012, .032, .019), seg=10, rings=8)
            b.superellipsoid(Material("skin", (1.45, 1.6, 1.8, 1.0)), (side * .032, .152, .088),
                             (.013, .008, .006), seg=8, rings=6)
            b.superellipsoid(self.black, (side * .032, .152, .0945), (.0055, .0058, .003), seg=8, rings=6)
        if o.head == "helmet":
            shell = Material("camo_" + o.camo, (0.8, 0.82, 0.7, 1.0), uv_scale=(2.0, 1.0))
            b.loft(shell, [(.292, .012, .014, 0, -.012), (.278, .072, .082, 0, -.012),
                           (.245, .103, .116, 0, -.012), (.205, .112, .125, 0, -.012),
                           (.182, .122, .136, 0, -.012)], seg=22, caps=False)
            b.box(self.black, (0, .235, .115), (.045, .03, .012))
            for side in (-1, 1):
                b.tube(self.black, (side * .095, .19, 0), (side * .03, .035, .055), .006)
        elif o.head == "cap":
            cap = Material("camo_" + o.camo, (0.65, 0.66, 0.6, 1.0))
            b.loft(cap, [(.285, .025, .03, 0, -.008), (.265, .078, .09, 0, -.008),
                         (.205, .094, .105, 0, -.004)], seg=18, caps=False)
            b.superellipsoid(cap, (0, .207, .115), (.066, .007, .055), .6, 1.0)
        else:
            b.loft(hair, [(.272, .02, .025, 0, -.012), (.255, .074, .084, 0, -.012),
                          (.215, .093, .103, 0, -.014), (.18, .091, .09, 0, -.022)], seg=20, caps=False)
            b.superellipsoid(hair, (0, .14, -.045), (.085, .07, .058))
        if o.beard:
            b.superellipsoid(hair, (0, .062, .058), (.062, .04, .045), .8, .8)
            b.box(hair, (0, .098, .098), (.056, .011, .008))
        if o.glasses:
            lens = Material("gun_metal", (0.35, 0.4, 0.45, 1.0), metal=1.0, bump=0.0)
            for side in (-1, 1):
                b.superellipsoid(lens, (side * .034, .153, .101), (.028, .017, .006), .5, .6)
                b.tube(self.black, (side * .06, .157, .098), (side * .093, .155, .0), .004, seg=6)
            b.box(self.black, (0, .158, .104), (.016, .005, .005))
        if o.scarf:
            scarf = Material("camo_urban", (0.8, 0.7, 0.55, 1.0), uv_scale=(3.0, 1.5))
            b.loft(scarf, [(.12, .09, .106, 0, .004), (.075, .083, .102, 0, .012),
                           (.03, .07, .074, 0, .012), (-.01, .085, .083, 0, .01)], seg=18, caps=False)
        return b.build()

    def build_upper_arm(self):
        b, w = MeshBuilder(), self.outfit.width
        b.superellipsoid(self.cloth, (0, -.01, 0), (.07 * w, .065, .068))
        b.loft(self.cloth, [(0.0, .066 * w, .066, 0, 0), (-.1, .058 * w, .06, 0, 0),
                            (-.22, .047 * w, .05, 0, 0), (-.31, .043, .045, 0, 0)])
        b.superellipsoid(self.belt, (0, -.11, .052), (.03, .035, .01), .3, .3)
        return b.build()

    def build_forearm(self):
        b, w = MeshBuilder(), self.outfit.width
        b.superellipsoid(self.cloth, (0, 0, 0), (.046 * w, .046, .048))
        b.loft(self.cloth, [(0.0, .045 * w, .047, 0, 0), (-.07, .047 * w, .048, 0, 0),
                            (-.17, .036, .037, 0, 0)])
        b.loft(self.skin, [(-.16, .031, .03, 0, 0), (-.27, .025, .021, 0, 0)])
        b.loft(self.cloth, [(-.15, .042, .043, 0, 0), (-.175, .041, .042, 0, 0)])
        return b.build()

    def build_hand(self, side):
        b = MeshBuilder()
        glove = Material("gun_plastic", (1.7, 1.55, 1.3, 1.0))
        b.superellipsoid(glove, (0, -.04, 0), (.022, .045, .038), .5, .5)
        for i in range(4):
            z = .026 - i * .018
            x = -side * .012
            b.tube(self.skin, (0, -.078, z), (x, -.112, z), .0095, .0085, seg=7)
            b.tube(self.skin, (x, -.112, z), (x - side * .022, -.128, z), .0085, .0072, seg=7)
        b.tube(glove, (-side * .008, -.025, .032), (-side * .032, -.06, .05), .013, .011, seg=8)
        b.tube(self.skin, (-side * .032, -.06, .05), (-side * .04, -.09, .052), .0105, .008, seg=8)
        return b.build()

    def build_thigh(self):
        b, w = MeshBuilder(), self.outfit.width
        b.loft(self.cloth, [(0.03, .085 * w, .092, 0, 0), (-.12, .086 * w, .09, 0, 0),
                            (-.3, .067 * w, .07, 0, 0), (-.46, .056, .062, 0, 0)])
        # جيب جانبي على الجهتين
        for side in (-1, 1):
            b.superellipsoid(self.cloth, (side * .072 * w, -.26, 0), (.022, .075, .052), .3, .3)
        return b.build()

    def build_shin(self):
        b, w = MeshBuilder(), self.outfit.width
        b.superellipsoid(self.cloth, (0, 0, .004), (.058 * w, .06, .064))
        b.superellipsoid(self.black, (0, -.005, .058), (.048, .06, .022), .5, .7)
        b.loft(self.cloth, [(0.0, .056 * w, .06, 0, 0), (-.12, .058 * w, .065, 0, -.008),
                            (-.24, .05, .052, 0, -.004), (-.29, .058, .06, 0, 0)])
        return b.build()

    def build_boot(self):
        b = MeshBuilder()
        leather = Material("gun_plastic", (1.5, 1.15, 0.8, 1.0), bump=1.4)
        b.loft(leather, [(.17, .056, .06, 0, 0), (.08, .05, .056, 0, 0),
                         (.0, .052, .064, 0, .008), (-.05, .056, .072, 0, .015)])
        b.superellipsoid(leather, (0, -.038, .075), (.058, .045, .11), .7, .6)
        b.superellipsoid(self.black, (0, -.074, .05), (.064, .02, .145), .25, .55)
        for i in range(4):
            b.box(self.belt, (0, .11 - i * .035, .058 + i * .003), (.055, .008, .008))
        return b.build()

    def release(self):
        for model in self.parts.values():
            model.release()


# ============================================================
# أرقام الأسلحة
# ============================================================
@dataclass(frozen=True)
class WeaponSpec:
    key: str
    name_ar: str
    name_en: str
    kind_ar: str
    kind_en: str
    damage: float
    fire_rate: float
    mag: int
    reserve: int
    reload_time: float
    recoil: float
    spread: float
    max_range: float
    move_speed: float
    pellets: int
    auto: bool
    price: int


WEAPONS = {
    "pistol": WeaponSpec("pistol", "صقر 9", "Falcon 9", "مسدس", "Pistol",
                         24, 4.0, 15, 90, 1.4, 1.2, 1.6, 55, 1.00, 1, False, 0),
    "smg": WeaponSpec("smg", "عقرب", "Scorpion", "رشاش خفيف", "SMG",
                      18, 12.5, 32, 192, 1.9, 0.8, 2.8, 60, 0.97, 1, True, 600),
    "shotgun": WeaponSpec("shotgun", "الرعد", "Thunder", "شوتجن", "Shotgun",
                          14, 1.1, 8, 48, 3.0, 4.2, 5.5, 32, 0.90, 9, False, 1200),
    "rifle": WeaponSpec("rifle", "النمر", "Tiger AR", "بندقية هجومية", "Assault Rifle",
                        31, 9.0, 30, 180, 2.4, 1.5, 1.8, 110, 0.91, 1, True, 2200),
    "sniper": WeaponSpec("sniper", "عين العقاب", "Eagle Eye", "بندقية قناص", "Sniper",
                         130, 0.8, 5, 30, 3.3, 5.0, 0.15, 220, 0.83, 1, False, 4000),
}


# ============================================================
# موديلات الأسلحة (الماسورة نحو +Z والمحور عند المقبض)
# ============================================================
class WeaponModel:
    def __init__(self, key):
        self.key = key
        self.metal = Material("gun_metal", metal=0.75)
        self.plastic = Material("gun_plastic")
        self.wood = Material("wood_plain", (0.72, 0.55, 0.42, 1.0), uv_scale=(1.0, 3.0))
        self.strap = Material("belt")
        self.lens = Material("glass", (0.5, 0.8, 1.3, 1.0), metal=0.9, emissive=0.08)
        body, mag, action = MeshBuilder(), MeshBuilder(), MeshBuilder()
        getattr(self, "build_" + key)(body, mag, action)
        self.body = body.build()
        self.mag = mag.build()        # يتحرك أثناء إعادة التلقيم
        self.action = action.build()  # المضخة أو أجزاء السحب

    def grip(self, b, tilt=0.28, length=0.11):
        m = mat_chain(mat_translate(0, -.02, -.01), mat_rot_x(tilt))
        b.superellipsoid(self.plastic, (0, -length / 2, 0), (.018, length / 2 + .008, .027), .35, .5, matrix=m)

    def trigger(self, b, z=0.05):
        pts = [(0, -.015, z - .032), (0, -.058, z - .022), (0, -.062, z + .022), (0, -.015, z + .042)]
        for a, c in zip(pts, pts[1:]):
            b.tube(self.metal, a, c, .0045, seg=7)
        b.tube(self.metal, (0, -.012, z), (0, -.032, z - .006), .004, seg=7)
        b.tube(self.metal, (0, -.032, z - .006), (0, -.045, z + .002), .0038, seg=7)

    def sights(self, b, rear_z, front_z, y):
        for x in (-.012, .012):
            b.box(self.metal, (x, y + .012, rear_z), (.008, .026, .012))
        b.box(self.metal, (0, y + .002, rear_z), (.034, .008, .016))
        b.box(self.metal, (0, y + .014, front_z), (.005, .03, .008))
        b.box(self.metal, (0, y - .002, front_z), (.018, .01, .022))

    def build_pistol(self, body, mag, action):
        action.superellipsoid(self.metal, (0, .033, .07), (.019, .026, .12), .2, .15)
        for i in range(6):
            action.box(self.plastic, (0, .033, -.03 + i * .009), (.0405, .036, .004))
        self.sights(action, -.035, .175, .058)
        body.superellipsoid(self.plastic, (0, -.002, .065), (.017, .016, .105), .25, .2)
        body.tube(self.metal, (0, .033, .18), (0, .033, .215), .011)
        body.tube(self.plastic, (0, .033, .212), (0, .033, .222), .0125)
        self.grip(body, 0.26, 0.11)
        body.superellipsoid(self.plastic, (0, .008, -.052), (.014, .009, .026), .5, .5)
        self.trigger(body)
        mag.box(self.metal, (0, -.085, -.035), (.024, .09, .038),
                matrix=None)
        mag.box(self.plastic, (0, -.138, -.047), (.034, .016, .055))
        self.muzzle, self.support = vec3(0, .033, .23), vec3(-.01, -.07, -.01)
        self.eject, self.mag_home = vec3(.022, .04, .05), vec3(0, -.085, -.035)

    def build_smg(self, body, mag, action):
        body.superellipsoid(self.metal, (0, .035, .06), (.027, .038, .17), .25, .2)
        body.superellipsoid(self.plastic, (0, .025, .24), (.03, .03, .07), .3, .3)
        body.tube(self.metal, (0, .038, .22), (0, .038, .34), .011)
        body.tube(self.plastic, (0, .038, .32), (0, .038, .46), .024, seg=16)  # كاتم صوت
        for i in range(4):
            body.tube(self.metal, (0, .038, .34 + i * .032), (0, .038, .346 + i * .032), .0255)
        self.grip(body)
        self.trigger(body)
        for x in (-.018, .018):
            body.tube(self.metal, (x, .05, -.1), (x, .045, -.29), .006)
        body.superellipsoid(self.plastic, (0, .02, -.3), (.025, .06, .014), .3, .3)
        body.tube(self.plastic, (0, .0, .24), (0, -.085, .235), .016)  # مقبض أمامي
        self.sights(body, -.07, .2, .072)
        mag.box(self.metal, (0, -.095, .105), (.026, .19, .042))
        mag.box(self.plastic, (0, -.195, .105), (.032, .018, .05))
        action.box(self.plastic, (.034, .055, .08), (.016, .014, .03))
        self.muzzle, self.support = vec3(0, .038, .47), vec3(0, -.04, .235)
        self.eject, self.mag_home = vec3(.032, .05, .09), vec3(0, -.095, .105)

    def build_shotgun(self, body, mag, action):
        body.superellipsoid(self.metal, (0, .03, .06), (.027, .04, .13), .25, .25)
        body.tube(self.metal, (0, .05, .17), (0, .05, .72), .017)
        body.tube(self.plastic, (0, .05, .70), (0, .05, .74), .02)
        body.tube(self.metal, (0, .01, .17), (0, .01, .62), .015)
        body.box(self.metal, (0, .03, .6), (.02, .06, .022))
        self.grip(body, 0.55, 0.1)
        self.trigger(body)
        body.loft(self.wood, [(.0, .022, .032, 0, 0), (-.12, .022, .045, 0, 0),
                              (-.28, .024, .064, 0, 0)],
                  matrix=mat_chain(mat_translate(0, .022, -.06), mat_rot_x(math.pi / 2 - 0.14)))
        body.superellipsoid(self.plastic, (0, -.018, -.345), (.027, .068, .012), .3, .3)
        body.tube(self.strap, (0, -.045, -.29), (0, -.07, .1), .006)
        body.tube(self.strap, (0, -.07, .1), (0, -.01, .55), .006)
        self.sights(body, -.04, .69, .066)
        action.superellipsoid(self.wood, (0, .006, .37), (.031, .032, .1), .35, .9)
        for i in range(7):
            action.tube(self.plastic, (0, .006, .3 + i * .023), (0, .006, .307 + i * .023), .0335)
        for i in range(4):
            mag.tube(Material("barrel_red"), (.036, .03, -.02 + i * .033), (.036, .072, -.02 + i * .033), .011)
        self.muzzle, self.support = vec3(0, .05, .75), vec3(0, -.015, .37)
        self.eject, self.mag_home = vec3(.032, .045, .07), vec3(.036, .05, .03)

    def build_rifle(self, body, mag, action):
        body.superellipsoid(self.metal, (0, .042, .07), (.027, .03, .18), .2, .15)
        body.superellipsoid(self.metal, (0, .002, .04), (.023, .022, .12), .25, .2)
        body.superellipsoid(self.plastic, (0, .033, .35), (.033, .037, .12), .3, .4)
        for i in range(6):
            body.box(self.metal, (0, .072, .26 + i * .035), (.022, .008, .018))
        body.tube(self.metal, (0, .042, .46), (0, .042, .64), .01)
        body.tube(self.metal, (0, .042, .62), (0, .042, .69), .016)
        self.grip(body)
        self.trigger(body)
        body.tube(self.metal, (0, .035, -.1), (0, .035, -.25), .018)
        body.superellipsoid(self.plastic, (0, .012, -.27), (.022, .058, .07), .3, .3)
        body.superellipsoid(self.plastic, (0, .0, -.345), (.026, .074, .013), .3, .3)
        body.tube(self.plastic, (0, .0, .36), (0, -.075, .37), .017)
        self.sights(body, -.06, .55, .072)
        for i in range(4):
            seg_m = mat_chain(mat_translate(0, -.045 - i * .04, .115 + i * i * .006),
                              mat_rot_x(-0.09 * i))
            mag.superellipsoid(self.metal, (0, 0, 0), (.016, .027, .036), .2, .2, matrix=seg_m)
        action.box(self.plastic, (0, .068, -.105), (.05, .012, .024))
        self.muzzle, self.support = vec3(0, .042, .70), vec3(0, -.02, .365)
        self.eject, self.mag_home = vec3(.032, .045, .09), vec3(0, -.105, .135)

    def build_sniper(self, body, mag, action):
        body.superellipsoid(self.metal, (0, .04, .08), (.028, .032, .19), .25, .2)
        body.superellipsoid(self.wood, (0, .008, .26), (.031, .026, .18), .35, .5)
        body.tube(self.metal, (0, .045, .26), (0, .045, .92), .014, .012)
        body.tube(self.metal, (0, .045, .9), (0, .045, 1.0), .023)
        self.grip(body, 0.42)
        self.trigger(body)
        body.superellipsoid(self.wood, (0, .002, -.23), (.025, .055, .15), .35, .35)
        body.superellipsoid(self.wood, (0, .062, -.24), (.022, .018, .085), .5, .5)
        body.superellipsoid(self.plastic, (0, -.005, -.385), (.028, .082, .014), .3, .3)
        # المنظار الكبير
        body.tube(self.plastic, (0, .125, -.06), (0, .125, .24), .024, seg=16)
        body.tube(self.plastic, (0, .125, .22), (0, .125, .32), .024, .04, seg=16)
        body.tube(self.plastic, (0, .125, -.12), (0, .125, -.05), .033, .024, seg=16)
        body.tube(self.lens, (0, .125, .319), (0, .125, .322), .036, seg=16)
        body.tube(self.lens, (0, .125, -.123), (0, .125, -.12), .028, seg=16)
        body.tube(self.metal, (0, .14, .09), (0, .172, .09), .014)
        for z in (.0, .18):
            body.box(self.metal, (0, .085, z), (.022, .05, .024))
        for x in (-.022, .022):
            body.tube(self.metal, (x, .0, .42), (x * 3.5, -.02, .66), .007)  # حامل ثنائي مطوي
        self.sights(body, -.1, .88, .06)
        mag.superellipsoid(self.metal, (0, -.045, .1), (.018, .04, .045), .2, .2)
        action.tube(self.metal, (.025, .05, -.04), (.075, .025, -.05), .007)
        action.superellipsoid(self.plastic, (.082, .022, -.052), (.014, .014, .014))
        self.muzzle, self.support = vec3(0, .045, 1.01), vec3(0, -.02, .33)
        self.eject, self.mag_home = vec3(.032, .05, .05), vec3(0, -.045, .1)

    def release(self):
        for model in (self.body, self.mag, self.action):
            model.release() 

# ============================================================
# تشكيل النص العربي وترتيبه من اليمين لليسار
# ============================================================
# لكل حرف: (بداية أشكاله في جدول Unicode، عدد الأشكال)
ARABIC_FORMS = {
    "ء": (0xFE80, 1), "آ": (0xFE81, 2), "أ": (0xFE83, 2), "ؤ": (0xFE85, 2), "إ": (0xFE87, 2),
    "ئ": (0xFE89, 4), "ا": (0xFE8D, 2), "ب": (0xFE8F, 4), "ة": (0xFE93, 2), "ت": (0xFE95, 4),
    "ث": (0xFE99, 4), "ج": (0xFE9D, 4), "ح": (0xFEA1, 4), "خ": (0xFEA5, 4), "د": (0xFEA9, 2),
    "ذ": (0xFEAB, 2), "ر": (0xFEAD, 2), "ز": (0xFEAF, 2), "س": (0xFEB1, 4), "ش": (0xFEB5, 4),
    "ص": (0xFEB9, 4), "ض": (0xFEBD, 4), "ط": (0xFEC1, 4), "ظ": (0xFEC5, 4), "ع": (0xFEC9, 4),
    "غ": (0xFECD, 4), "ف": (0xFED1, 4), "ق": (0xFED5, 4), "ك": (0xFED9, 4), "ل": (0xFEDD, 4),
    "م": (0xFEE1, 4), "ن": (0xFEE5, 4), "ه": (0xFEE9, 4), "و": (0xFEED, 2), "ى": (0xFEEF, 2),
    "ي": (0xFEF1, 4),
}
LAM_ALEF = {"آ": 0xFEF5, "أ": 0xFEF7, "إ": 0xFEF9, "ا": 0xFEFB}


def is_arabic(text):
    return any("\u0600" <= ch <= "\u06FF" for ch in text)


def shape_arabic(text):
    if not is_arabic(text):
        return text
    out = []
    i = 0
    joins_next = False  # هل الحرف السابق يتصل بما بعده
    while i < len(text):
        ch = text[i]
        if ch not in ARABIC_FORMS:
            out.append(ch)
            joins_next = False
            i += 1
            continue
        start, count = ARABIC_FORMS[ch]
        nxt = text[i + 1] if i + 1 < len(text) else ""
        if ch == "ل" and nxt in LAM_ALEF:
            out.append(chr(LAM_ALEF[nxt] + (1 if joins_next else 0)))
            joins_next = False
            i += 2
            continue
        prev_link = joins_next and count >= 2
        next_link = count == 4 and nxt in ARABIC_FORMS and ARABIC_FORMS[nxt][1] >= 2
        if prev_link and next_link:
            form = 3
        elif prev_link:
            form = 1
        elif next_link:
            form = 2
        else:
            form = 0
        out.append(chr(start + form))
        joins_next = next_link
        i += 1
    # عكس الترتيب مع الحفاظ على اتجاه الأرقام والكلمات اللاتينية
    shaped = "".join(out)
    runs, current, i = [], "", 0
    while i < len(shaped):
        ch = shaped[i]
        if ch.isascii() and ch.isalnum():
            j = i
            while j < len(shaped) and shaped[j].isascii() and (shaped[j].isalnum() or shaped[j] in " .:/+-%"):
                j += 1
            while not (shaped[j - 1].isalnum() or shaped[j - 1] == "%"):
                j -= 1
            runs.append(shaped[i:j])
            i = j
        else:
            current = {"(": ")", ")": "(", "[": "]", "]": "["}.get(ch, ch)
            runs.append(current)
            i += 1
    return "".join(reversed(runs))


# ============================================================
# نصوص اللعبة بالعربي والإنجليزي: المفتاح -> (عربي، إنجليزي)
# ============================================================
TEXTS = {
    "play": ("العب", "Play"), "levels": ("اختيار المرحلة", "Select Level"),
    "weapon_shop": ("متجر الأسلحة", "Weapon Shop"), "char_shop": ("متجر الشخصيات", "Character Shop"),
    "settings": ("الإعدادات", "Settings"), "quit": ("خروج", "Quit"), "back": ("رجوع", "Back"),
    "resume": ("استئناف", "Resume"), "main_menu": ("القائمة الرئيسية", "Main Menu"),
    "paused": ("إيقاف مؤقت", "Paused"), "next": ("المرحلة التالية", "Next Level"),
    "retry": ("إعادة المحاولة", "Retry"), "victory": ("انتصار", "Victory"),
    "defeat": ("خسرت المعركة", "Defeated"), "coins": ("العملات", "Coins"),
    "kills": ("عدد القتلى", "Kills"), "earned": ("العملات المكتسبة", "Coins earned"),
    "level": ("المرحلة", "Level"), "enemies": ("الأعداء المتبقون", "Enemies left"),
    "obj_kill": ("اقضِ على جميع الأعداء", "Eliminate all enemies"),
    "obj_flag": ("اتجه إلى العلم", "Reach the flag"),
    "reloading": ("إعادة التلقيم", "Reloading"), "low_ammo": ("الطلقات قليلة", "Low ammo"),
    "all_dead": ("تم القضاء على جميع الأعداء، اتجه إلى العلم", "All enemies down, go to the flag"),
    "flag_taken": ("تم أخذ العلم", "Flag captured"),
    "buy": ("شراء", "Buy"), "select": ("اختيار", "Select"), "owned": ("مملوك", "Owned"),
    "in_use": ("مستخدم", "In use"), "price": ("السعر", "Price"), "damage": ("الضرر", "Damage"),
    "no_coins": ("العملات غير كافية", "Not enough coins"), "slot": ("الخانة", "Slot"),
    "sound": ("الصوت", "Sound"), "on": ("تشغيل", "On"), "off": ("إيقاف", "Off"),
    "difficulty": ("مستوى الصعوبة", "Difficulty"), "easy": ("سهل", "Easy"),
    "medium": ("متوسط", "Medium"), "hard": ("صعب", "Hard"),
    "sensitivity": ("حساسية الماوس", "Mouse sensitivity"),
    "quality": ("جودة الرسوميات", "Graphics quality"), "low": ("منخفضة", "Low"),
    "high": ("عالية", "High"), "language": ("اللغة", "Language"),
    "lang_name": ("العربية", "English"), "aim_assist": ("مساعد التصويب", "Aim assist"),
    "loading": ("جاري تجهيز ساحة القتال", "Preparing the battlefield"),
    "speed": ("السرعة", "Speed"), "health": ("الصحة", "Health"),
}


class Localizer:
    def __init__(self):
        self.lang = "ar"
        self.fonts = {}
        self.cache = {}
        self.arabic_font = None
        pygame.font.init()
        for name in ("tahoma", "segoeui", "arial", "notonaskharabic", "notosansarabic",
                     "dejavusans", "geezapro", "kacstbook"):
            path = pygame.font.match_font(name)
            if path is None:
                continue
            metrics = pygame.font.Font(path, 20).metrics(chr(0xFE91))
            if metrics and metrics[0] is not None:
                self.arabic_font = path
                break

    def set_language(self, lang):
        self.lang = "ar" if lang == "ar" and self.arabic_font else "en"
        self.cache.clear()

    def text(self, key):
        pair = TEXTS.get(key, (key, key))
        return pair[0] if self.lang == "ar" else pair[1]

    def render(self, string, size, color=(255, 255, 255)):
        key = (string, size, color)
        if key not in self.cache:
            if (size) not in self.fonts:
                self.fonts[size] = pygame.font.Font(self.arabic_font, size)
            if len(self.cache) > 600:
                self.cache.clear()
            self.cache[key] = self.fonts[size].render(shape_arabic(string), True, color)
        return self.cache[key]


# ============================================================
# الشخصيات ومستويات الصعوبة
# ============================================================
@dataclass(frozen=True)
class CharacterSpec:
    key: str
    name_ar: str
    name_en: str
    price: int
    health: int
    speed: float
    outfit: Outfit


CHARACTERS = {
    "recruit": CharacterSpec("recruit", "المجند", "Recruit", 0, 100, 1.00,
                             Outfit(camo="woodland", head="helmet")),
    "scout": CharacterSpec("scout", "الكشاف", "Scout", 800, 100, 1.10,
                           Outfit(camo="urban", head="cap", scarf=True, width=0.93,
                                  skin=(0.92, 0.88, 0.84, 1.0))),
    "desert": CharacterSpec("desert", "ذئب الصحراء", "Desert Wolf", 1800, 110, 1.04,
                            Outfit(camo="desert", head="hair", beard=True, glasses=True,
                                   vest=(0.8, 0.72, 0.55, 1.0))),
    "tank_man": CharacterSpec("tank_man", "المدرع", "Juggernaut", 3200, 130, 0.95,
                              Outfit(camo="urban", head="helmet", glasses=True, width=1.14,
                                     height=1.03, vest=(0.4, 0.42, 0.45, 1.0))),
    "hero": CharacterSpec("hero", "بطل العلم", "Flag Hero", 6000, 125, 1.08,
                          Outfit(camo="woodland", head="cap", beard=True, glasses=True,
                                 height=1.02, vest=(0.55, 0.36, 0.3, 1.0))),
}

DIFFICULTY = {
    "easy": {"damage": 0.6, "accuracy": 0.7, "reaction": 1.4, "health": 0.85},
    "medium": {"damage": 1.0, "accuracy": 1.0, "reaction": 1.0, "health": 1.0},
    "hard": {"damage": 1.35, "accuracy": 1.25, "reaction": 0.7, "health": 1.2},
}


# ============================================================
# الحفظ والتحميل
# ============================================================
class SaveData:
    def __init__(self, path=SAVE_FILE):
        self.path = path
        self.data = self.defaults()
        self.load()

    def defaults(self):
        return {"unlocked": 1, "coins": 0, "weapons": ["pistol", "smg"], "characters": ["recruit"],
                "loadout": ["smg", "pistol"], "character": "recruit",
                "settings": {"sound": True, "difficulty": "medium", "sensitivity": 5,
                             "quality": "medium", "language": "en", "aim_assist": False}}

    def load(self):
        try:
            with open(self.path, "r", encoding="utf-8") as handle:
                raw = json.load(handle)
            base = self.defaults()
            base["unlocked"] = min(TOTAL_LEVELS, max(1, int(raw.get("unlocked", 1))))
            base["coins"] = max(0, int(raw.get("coins", 0)))
            base["weapons"] = sorted({w for w in raw.get("weapons", []) if w in WEAPONS} | {"pistol", "smg"})
            base["characters"] = sorted({c for c in raw.get("characters", []) if c in CHARACTERS} | {"recruit"})
            loadout = [w for w in raw.get("loadout", []) if w in base["weapons"]]
            if len(loadout) == 2 and loadout[0] != loadout[1]:
                base["loadout"] = loadout
            if raw.get("character") in base["characters"]:
                base["character"] = raw["character"]
            settings = raw.get("settings", {})
            out = base["settings"]
            out["sound"] = bool(settings.get("sound", True))
            out["aim_assist"] = bool(settings.get("aim_assist", False))
            out["sensitivity"] = min(10, max(1, int(settings.get("sensitivity", 5))))
            for key, allowed in (("difficulty", DIFFICULTY), ("quality", QUALITY_PRESETS),
                                 ("language", ("ar", "en"))):
                if settings.get(key) in allowed:
                    out[key] = settings[key]
            self.data = base
        except (OSError, ValueError, TypeError, AttributeError, OverflowError):
            self.data = self.defaults()

    def save(self):
        try:
            temp = self.path + ".tmp"
            with open(temp, "w", encoding="utf-8") as handle:
                json.dump(self.data, handle, ensure_ascii=False, indent=2)
            os.replace(temp, self.path)
        except OSError as error:
            print("Save failed:", error)


# ============================================================
# أدوات توليد الموجات الصوتية
# ============================================================
SOUND_RNG = np.random.default_rng(77)


def timeline(duration):
    return np.arange(int(SAMPLE_RATE * duration), dtype=np.float32) / SAMPLE_RATE


def white(n):
    return SOUND_RNG.uniform(-1.0, 1.0, n).astype(np.float32)


def lowpass(signal, width):
    if width <= 1:
        return signal
    padded = np.concatenate([np.zeros(width), signal])
    total = np.cumsum(padded)
    return ((total[width:] - total[:-width]) / width).astype(np.float32)


def decay(t, rate, attack=0.002):
    return np.exp(-t * rate) * np.clip(t / attack, 0.0, 1.0)


def sweep(t, f0, f1, rate):
    # نغمة يهبط ترددها مع الزمن
    freq = f1 + (f0 - f1) * np.exp(-t * rate)
    return np.sin(TAU * np.cumsum(freq) / SAMPLE_RATE)


def echo(signal, delay, gain, repeats):
    step = int(delay * SAMPLE_RATE)
    out = np.zeros(len(signal) + step * repeats, dtype=np.float32)
    for i in range(repeats + 1):
        out[i * step:i * step + len(signal)] += lowpass(signal, 1 + i * 6) * gain ** i
    return out


def place(total, parts):
    out = np.zeros(int(total * SAMPLE_RATE), dtype=np.float32)
    for start, sig in parts:
        a = int(start * SAMPLE_RATE)
        length = max(0, min(len(sig), len(out) - a))
        out[a:a + length] += sig[:length]
    return out


def metal_click(freq, duration=0.07):
    t = timeline(duration)
    tone = sum(np.sin(TAU * freq * m * t) / (i + 1) for i, m in enumerate((1.0, 1.73, 2.91)))
    return (tone * 0.3 + white(len(t)) * 0.6) * decay(t, 75, 0.0005)


def gunshot(duration, noise_rate, soft, thump_f, thump_gain):
    t = timeline(duration)
    crack = white(len(t)) * decay(t, noise_rate * 3.5, 0.0005)
    body = lowpass(white(len(t)), soft) * decay(t, noise_rate, 0.001) * 2.2
    thump = sweep(t, thump_f * 2.5, thump_f, 30) * decay(t, noise_rate * 0.8) * thump_gain
    return np.tanh((crack * 0.8 + body + thump) * 1.6)


# ============================================================
# دالة مستقلة لكل صوت
# ============================================================
def sound_pistol():
    return gunshot(0.28, 24, 3, 160, 0.6)


def sound_smg():
    return gunshot(0.18, 34, 4, 190, 0.4) * 0.8


def sound_rifle():
    return echo(gunshot(0.35, 17, 8, 95, 0.9), 0.09, 0.25, 2)


def sound_sniper():
    return echo(gunshot(0.6, 8, 10, 70, 1.2), 0.19, 0.42, 5)


def sound_shotgun():
    return echo(gunshot(0.65, 7, 22, 48, 1.5), 0.11, 0.3, 2)


def sound_reload_out():
    t = timeline(0.18)
    slide = lowpass(white(len(t)), 5) * decay(t, 16, 0.02)
    return place(0.3, [(0.0, metal_click(1500)), (0.05, slide)])


def sound_reload_in():
    return place(0.3, [(0.0, metal_click(900)), (0.09, metal_click(620, 0.12))])


def sound_reload_slide():
    t = timeline(0.12)
    scrape = lowpass(white(len(t)), 3) * np.sin(math.pi * t / 0.12) * 0.5
    return place(0.35, [(0.0, scrape), (0.1, metal_click(2100)), (0.19, metal_click(1300))])


def sound_empty():
    return place(0.12, [(0.0, metal_click(2600, 0.05) * 0.6)])


def sound_step_asphalt():
    t = timeline(0.11)
    heel = sweep(t, 220, 70, 60) * decay(t, 55) * 0.7
    return heel + lowpass(white(len(t)), 4) * decay(t, 48) * 0.6


def sound_step_dirt():
    t = timeline(0.17)
    grains = (SOUND_RNG.random(len(t)) > 0.985) * white(len(t))
    return lowpass(white(len(t)), 18) * decay(t, 28, 0.012) * 1.8 + grains * decay(t, 20) * 0.5


def sound_jump():
    t = timeline(0.2)
    return lowpass(white(len(t)), 30) * np.sin(math.pi * t / 0.2) * 1.8


def sound_land():
    t = timeline(0.25)
    return sweep(t, 140, 42, 20) * decay(t, 18) + lowpass(white(len(t)), 14) * decay(t, 24)


def sound_player_hurt():
    t = timeline(0.3)
    voice = sum(np.sin(TAU * np.cumsum((150 - 160 * t) * h) / SAMPLE_RATE) / h for h in range(1, 6))
    return voice * decay(t, 11, 0.02) * 0.45 + lowpass(white(len(t)), 12) * decay(t, 35)


def sound_enemy_hurt():
    t = timeline(0.16)
    return sweep(t, 420, 240, 14) * decay(t, 20) * 0.5 + lowpass(white(len(t)), 7) * decay(t, 40)


def sound_enemy_death():
    t = timeline(0.7)
    voice = sum(np.sin(TAU * np.cumsum((190 - 140 * t) * h) / SAMPLE_RATE) / h for h in range(1, 5))
    fall = lowpass(white(int(0.2 * SAMPLE_RATE)), 40) * decay(timeline(0.2), 18) * 3.0
    return place(0.75, [(0.0, voice * decay(t, 5, 0.04) * 0.4), (0.45, fall)])


def sound_explosion():
    t = timeline(1.6)
    boom = sweep(t, 90, 28, 4) * decay(t, 2.8) * 1.2
    roar = lowpass(white(len(t)), 28) * decay(t, 3.2, 0.004) * 3.5
    debris = (SOUND_RNG.random(len(t)) > 0.996) * white(len(t)) * decay(t, 2.5, 0.2)
    return np.tanh(boom + roar + lowpass(debris, 3) * 2.0)


def sound_tank_explosion():
    second = sound_explosion()
    t = timeline(1.0)
    clang = sum(np.sin(TAU * f * t) for f in (173, 289, 431)) * decay(t, 4) * 0.18
    return place(2.6, [(0.0, sound_explosion()), (0.02, clang), (0.35, second * 0.8), (0.8, second * 0.5)])


def sound_cannon():
    return echo(gunshot(0.9, 5, 36, 36, 1.8), 0.16, 0.35, 3)


def sound_coin():
    t = timeline(0.3)
    a = np.sin(TAU * 1318 * t) * decay(t, 16)
    b = np.sin(TAU * 1976 * t) * decay(t, 12)
    return place(0.4, [(0.0, a * 0.5), (0.08, b * 0.5)])


def sound_buy():
    notes = [np.sin(TAU * f * timeline(0.25)) * decay(timeline(0.25), 12) * 0.45
             for f in (784, 988, 1175, 1568)]
    return place(0.6, [(i * 0.08, n) for i, n in enumerate(notes)])


def sound_click():
    t = timeline(0.05)
    return np.sin(TAU * 700 * t) * decay(t, 90) * 0.6


def sound_win():
    parts = []
    for i, f in enumerate((523, 659, 784, 1046, 784, 1046)):
        t = timeline(0.55 if i == 5 else 0.2)
        tone = np.sin(TAU * f * t) + 0.35 * np.sin(TAU * f * 2 * t) + 0.15 * np.sin(TAU * f * 3 * t)
        parts.append((i * 0.15, tone * decay(t, 4 if i == 5 else 10, 0.01) * 0.4))
    return place(1.5, parts)


def sound_whiz():
    t = timeline(0.22)
    env = np.exp(-((t - 0.09) / 0.035) ** 2)
    return (sweep(t, 2600, 700, 14) * 0.35 + lowpass(white(len(t)), 3) * 0.5) * env


def sound_casing():
    t = timeline(0.12)
    ping = np.sin(TAU * 3400 * t) * decay(t, 45) * 0.3 + np.sin(TAU * 5100 * t) * decay(t, 60) * 0.2
    return place(0.3, [(0.0, ping), (0.13, ping * 0.5)])


# ============================================================
# مدير الصوت: التوليد والتشغيل حسب المسافة
# ============================================================
class SoundManager:
    NAMES = ("pistol", "smg", "rifle", "sniper", "shotgun", "reload_out", "reload_in",
             "reload_slide", "empty", "step_asphalt", "step_dirt", "jump", "land",
             "player_hurt", "enemy_hurt", "enemy_death", "explosion", "tank_explosion",
             "cannon", "coin", "buy", "click", "win", "whiz", "casing")

    def __init__(self):
        self.enabled = True
        self.sounds = {}
        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init(SAMPLE_RATE, -16, 2, 512)
            pygame.mixer.set_num_channels(32)
            frequency, _, channels = pygame.mixer.get_init()
        except pygame.error as error:
            print("Audio disabled:", error)
            return
        for name in self.NAMES:
            wave = globals()["sound_" + name]()
            if frequency != SAMPLE_RATE:
                count = int(len(wave) * frequency / SAMPLE_RATE)
                wave = np.interp(np.linspace(0, len(wave) - 1, count), np.arange(len(wave)), wave)
            data = (np.clip(wave, -1.0, 1.0) * 30000).astype(np.int16)
            if channels > 1:
                data = np.repeat(data[:, None], channels, axis=1)
            self.sounds[name] = pygame.sndarray.make_sound(np.ascontiguousarray(data))

    def play(self, name, distance=0.0, volume=1.0):
        sound = self.sounds.get(name)
        if not self.enabled or sound is None:
            return
        level = volume / (1.0 + (distance / 16.0) ** 2)
        if level < 0.015:
            return
        channel = sound.play()
        if channel is not None:
            channel.set_volume(min(1.0, level))

# ============================================================
# الراسم: يضبط المادة ثم يرسم الشبكة
# ============================================================
import heapq

MAP_HALF = 45.0
NAV_CELL = 1.5
NAV_N = int(MAP_HALF * 2 / NAV_CELL)
CHUNK_SIZE = 30.0


class Renderer:
    def __init__(self, textures):
        self.textures = textures
        self.program = None

    def begin(self, program):
        self.program = program
        program.use()

    def draw(self, mesh, material, matrix=None, tint=None, sway=0.0, flag=False):
        p = self.program
        color = material.tint if tint is None else tuple(a * b for a, b in zip(material.tint, tint))
        self.textures.bind(material.tex)
        p.mat4("uModel", mat_identity() if matrix is None else matrix)
        p.vec4("uTint", color)
        p.float("uMetal", material.metal)
        p.float("uEmissive", material.emissive)
        p.float("uBump", material.bump)
        p.vec2("uUVScale", *material.uv_scale)
        p.int("uInstanced", 1 if mesh.instances else 0)
        p.float("uSway", sway)
        p.float("uFlag", 1.0 if flag else 0.0)
        mesh.draw()

    def draw_model(self, model, matrix=None, tint=None):
        for mesh, material in model.parts:
            self.draw(mesh, material, matrix, tint)


# ============================================================
# صندوق التصادم
# ============================================================
@dataclass
class Collider:
    x0: float
    z0: float
    x1: float
    z1: float
    height: float
    surface: str = "concrete"  # concrete / wood / metal / sand / bark
    blocks_sight: bool = True


@dataclass
class LevelInfo:
    number: int
    enemy_count: int
    enemy_health: float
    accuracy: float
    reaction: float
    tank_count: int
    reward: int


def level_info(number):
    tanks = 0 if number < 8 else min(4, 1 + (number - 8) // 25)
    return LevelInfo(number, min(4 + number // 5, 22), 70 + number * 0.9,
                     0.24 + number * 0.0036, max(0.35, 1.15 - number * 0.008),
                     tanks, 100 + number * 12)


# ============================================================
# العالم: توليد المرحلة والتصادم والمسارات والرسم
# ============================================================
class World:
    def __init__(self, number, preset):
        self.info = level_info(number)
        self.preset = preset
        self.rng = random.Random(9000 + number * 7919)
        self.colliders = []
        self.reserved = []
        self.cover_points = []
        self.builders = {}
        self.leaf_items = {}
        self.grass_items = {}
        self.stone_items = {}
        self.chunks = []
        self.enemy_spawns = []
        self.tank_spawns = []
        rng = self.rng
        azimuth, elevation = rng.uniform(0, TAU), rng.uniform(0.65, 1.0)
        self.sun_dir = normalize(vec3(math.cos(azimuth) * math.cos(elevation), math.sin(elevation),
                                      math.sin(azimuth) * math.cos(elevation)))
        warm = rng.random()
        self.sun_color = (1.9, 1.68 - warm * 0.2, 1.38 - warm * 0.25)
        self.sky_color = (0.30, 0.38, 0.52)
        self.ground_color = (0.20, 0.17, 0.13)
        self.fog_color = (0.71 + warm * 0.05, 0.77, 0.83 - warm * 0.06)
        self.zenith = (0.24, 0.45, 0.76)
        self.road_x = rng.uniform(-8, 8)
        self.road_z = rng.uniform(-6, 8)
        self.player_start = vec3(self.road_x, 0, -40)
        if rng.random() < 0.5:
            self.flag_pos = vec3(self.road_x, 0, 37)
        else:
            self.flag_pos = vec3(rng.choice((-36.0, 36.0)), 0, self.road_z)
        self.reserve_corridor()
        self.build_ground()
        self.build_boundary()
        self.build_houses()
        self.build_street_items()
        self.build_cover()
        self.build_trees()
        self.scatter_ground_detail()
        self.bake_collision()
        self.place_spawns()
        self.finalize()
        self.build_flag()

    # ---------- أدوات المساحات ----------
    def reserve_corridor(self):
        rx, rz = self.road_x, self.road_z
        fx, fz = float(self.flag_pos[0]), float(self.flag_pos[2])
        self.reserved.append((rx - 1.8, -43, rx + 1.8, max(rz, fz) + 1.8 if fx == rx else rz + 1.8))
        if fx != rx:
            self.reserved.append((min(rx, fx) - 1.8, rz - 1.8, max(rx, fx) + 1.8, rz + 1.8))
        self.reserved.append((rx - 4, -44, rx + 4, -36))
        self.reserved.append((fx - 3.5, fz - 3.5, fx + 3.5, fz + 3.5))

    def is_free(self, x0, z0, x1, z1, margin=0.3):
        if x0 < -MAP_HALF + 1 or z0 < -MAP_HALF + 1 or x1 > MAP_HALF - 1 or z1 > MAP_HALF - 1:
            return False
        boxes = self.reserved + [(c.x0, c.z0, c.x1, c.z1) for c in self.colliders]
        return all(x1 + margin <= a or x0 - margin >= c or z1 + margin <= b or z0 - margin >= d
                   for a, b, c, d in boxes)

    def add_collider(self, x, z, w, d, height, surface="concrete", sight=True):
        self.colliders.append(Collider(x - w / 2, z - d / 2, x + w / 2, z + d / 2, height, surface, sight))

    def chunk_key(self, x, z):
        return int((x + MAP_HALF) // CHUNK_SIZE), int((z + MAP_HALF) // CHUNK_SIZE)

    def builder(self, x, z):
        return self.builders.setdefault(self.chunk_key(x, z), MeshBuilder())

    def flat(self, material, x0, z0, x1, z1, y, uv_scale=4.0):
        b = self.builder((x0 + x1) / 2, (z0 + z1) / 2)
        b.quad(material, (x0, y, z0), (x1, y, z0), (x1, y, z1), (x0, y, z1),
               (x0 / uv_scale, z0 / uv_scale, x1 / uv_scale, z1 / uv_scale))

    # ---------- الأرض والشوارع ----------
    def build_ground(self):
        rx, rz = self.road_x, self.road_z
        ground = Material("ground")
        step = 15.0
        for i in range(8):
            for j in range(8):
                x, z = -60 + i * step, -60 + j * step
                self.flat(ground, x, z, x + step, z + step, 0.0, 7.0)
        road, walk = Material("road"), Material("concrete")
        for k in range(12):
            a = -MAP_HALF + k * 7.5
            b = self.builder(rx, a + 3.75)
            b.quad(road, (rx - 4, .012, a), (rx + 4, .012, a), (rx + 4, .012, a + 7.5),
                   (rx - 4, .012, a + 7.5), (0, a / 8, 1, (a + 7.5) / 8))
            b = self.builder(a + 3.75, rz)
            b.quad(road, (a, .014, rz + 4), (a, .014, rz - 4), (a + 7.5, .014, rz - 4),
                   (a + 7.5, .014, rz + 4), (0, a / 8, 1, (a + 7.5) / 8))
            for side in (-1, 1):
                if abs(a + 3.75 - rz) > 9:
                    self.flat(walk, rx + side * 5 - 1, a, rx + side * 5 + 1, a + 7.5, 0.03, 2.5)
                if abs(a + 3.75 - rx) > 9:
                    self.flat(walk, a, rz + side * 5 - 1, a + 7.5, rz + side * 5 + 1, 0.035, 2.5)
        self.flat(Material("asphalt"), rx - 4, rz - 4, rx + 4, rz + 4, 0.018, 8.0)
        # خطوط عبور المشاة
        paint = Material("concrete", (1.4, 1.4, 1.35, 1.0))
        for i in range(7):
            o = -3.3 + i * 1.05
            for side in (-1, 1):
                self.flat(paint, rx + o, rz + side * 5.6 - 1.1, rx + o + .55, rz + side * 5.6 + 1.1, .024, 1.3)
                self.flat(paint, rx + side * 5.6 - 1.1, rz + o, rx + side * 5.6 + 1.1, rz + o + .55, .024, 1.3)

    def build_boundary(self):
        wall = Material("brick")
        for k in range(15):
            a = -MAP_HALF + k * 6 + 3
            for x, z, w, d in ((a, -MAP_HALF, 6, .6), (a, MAP_HALF, 6, .6),
                               (-MAP_HALF, a, .6, 6), (MAP_HALF, a, .6, 6)):
                b = self.builder(x, z)
                b.box(wall, (x, 1.6, z), (w, 3.2, d), uv_per_meter=0.45)
                b.box(Material("concrete"), (x, 3.28, z), (w + .1, .18, d + .15))
                self.add_collider(x, z, w, d, 3.4)

    # ---------- البيوت ----------
    def build_houses(self):
        rng = self.rng
        for gx in np.arange(-36, 37, 13.0):
            for gz in np.arange(-36, 37, 13.0):
                w, d = rng.uniform(6.5, 9.5), rng.uniform(6.5, 9.5)
                x, z = float(gx) + rng.uniform(-1.5, 1.5), float(gz) + rng.uniform(-1.5, 1.5)
                if abs(x - self.road_x) < w / 2 + 6.2 or abs(z - self.road_z) < d / 2 + 6.2:
                    continue
                if rng.random() < 0.18 or not self.is_free(x - w / 2, z - d / 2, x + w / 2, z + d / 2, 1.6):
                    continue
                self.build_house(x, z, w, d, rng.randint(1, 4))

    def build_house(self, x, z, w, d, floors):
        rng, b = self.rng, self.builder(x, z)
        floor_h = 3.0
        height = floors * floor_h
        style = rng.choice(("wall", "wall", "wall_blue", "wall_pink", "brick"))
        trim = Material("concrete", (1.1, 1.08, 1.02, 1.0))
        faces = ((0.0, d / 2, w), (math.pi / 2, w / 2, d), (math.pi, d / 2, w), (-math.pi / 2, w / 2, d))
        door_face = rng.randrange(4)
        for index, (angle, depth, width) in enumerate(faces):
            m = mat_chain(mat_translate(x, 0, z), mat_rot_y(angle), mat_translate(0, 0, depth))
            half = width / 2
            for f in range(floors):
                shade = 1.0 - 0.07 * (f % 2)
                wall = Material(style, (shade, shade, shade, 1.0))
                y0, y1 = f * floor_h, (f + 1) * floor_h
                uv = (0, 0, width / 2.5, 1.2) if style == "brick" else (index * .37, 0, index * .37 + width / 4, 1)
                b.quad(wall, (-half, y1, 0), (half, y1, 0), (half, y0, 0), (-half, y0, 0), uv, m)
                b.box(trim, (0, y1, .03), (width + .16, .14, .12), m)
                count = max(1, int(width // 2.8))
                for i in range(count):
                    wx = -half + (i + 0.5) * width / count
                    if f == 0 and index == door_face and i == count // 2:
                        self.add_door(b, m, wx)
                        continue
                    self.add_window(b, m, wx, y0 + 1.65)
                    if f > 0 and rng.random() < 0.18:
                        self.add_balcony(b, m, wx, y0 + 0.85)
                    elif rng.random() < 0.14:
                        self.add_ac(b, m, wx, y0 + 0.55)
        pipe = Material("gun_metal", (1.3, 1.3, 1.3, 1.0), metal=0.5)
        for px in (x - w / 2 - .1, x + w / 2 + .1):
            b.tube(pipe, (px, 0, z + d / 2 - .25), (px, height, z + d / 2 - .25), .065, seg=8)
            for f in range(floors):
                b.box(pipe, (px, f * 3 + 1.5, z + d / 2 - .25), (.17, .07, .17))
        self.add_roof(b, x, z, w, d, height)
        self.add_collider(x, z, w + .1, d + .1, height, "concrete")

    def add_window(self, b, m, x, y):
        rng = self.rng
        frame = Material("wood_plain", (0.75, 0.66, 0.55, 1.0))
        roll = rng.random()
        glass = "glass_lit" if roll < 0.16 else "glass_broken" if roll < 0.32 else "glass"
        b.quad(Material("gun_plastic", (0.45, 0.45, 0.5, 1.0)), (x - .55, y + .65, .012), (x + .55, y + .65, .012),
               (x + .55, y - .65, .012), (x - .55, y - .65, .012), matrix=m)
        b.quad(Material(glass, emissive=0.9 if glass == "glass_lit" else 0.0), (x - .55, y + .65, .035),
               (x + .55, y + .65, .035), (x + .55, y - .65, .035), (x - .55, y - .65, .035), matrix=m)
        for ox in (-.58, 0, .58):
            b.box(frame, (x + ox, y, .06), (.07, 1.36, .07), m)
        for oy in (-.68, .68):
            b.box(frame, (x, y + oy, .06), (1.24, .08, .08), m)
        b.box(Material("concrete"), (x, y - .77, .1), (1.4, .1, .2), m)
        if roll > 0.88:
            for i in range(3):
                plank = mat_chain(m, mat_translate(x, y - .38 + i * .38, .12), mat_rot_z(rng.uniform(-.14, .14)))
                b.box(Material("wood"), (0, 0, 0), (1.4, .2, .045), plank)

    def add_door(self, b, m, x):
        b.box(Material("wood", (0.7, 0.55, 0.42, 1.0)), (x, 1.12, .04), (1.15, 2.24, .08), m)
        frame = Material("concrete", (0.85, 0.82, 0.76, 1.0))
        for side in (-.66, .66):
            b.box(frame, (x + side, 1.2, .06), (.16, 2.4, .14), m)
        b.box(frame, (x, 2.36, .08), (1.6, .18, .22), m)
        b.box(frame, (x, .06, .3), (1.6, .12, .6), m)
        b.superellipsoid(Material("gun_metal", (2.0, 1.6, 0.9, 1.0), metal=0.9), (x + .4, 1.05, .11),
                         (.045, .045, .04), seg=8, rings=6, matrix=m)

    def add_balcony(self, b, m, x, y):
        b.box(Material("concrete"), (x, y, .45), (1.9, .14, .9), m)
        iron = Material("gun_metal", (0.8, 0.8, 0.8, 1.0), metal=0.7)
        for i in range(9):
            px = x - .9 + i * .225
            b.tube(iron, (px, y + .07, .86), (px, y + .95, .86), .016, seg=6, matrix=m, caps=False)
        for side in (-.9, .9):
            b.tube(iron, (x + side, y + .95, .03), (x + side, y + .95, .86), .03, seg=6, matrix=m)
        b.tube(iron, (x - .9, y + .95, .86), (x + .9, y + .95, .86), .032, seg=6, matrix=m)

    def add_ac(self, b, m, x, y):
        b.superellipsoid(Material("concrete", (1.25, 1.25, 1.22, 1.0)), (x, y, .17), (.4, .24, .17),
                         .2, .2, seg=12, rings=8, matrix=m)
        for i in range(5):
            b.box(Material("gun_plastic"), (x - .08, y - .14 + i * .07, .345), (.46, .022, .012), m)

    def add_roof(self, b, x, z, w, d, h):
        rng = self.rng
        kind = rng.choice(("flat", "flat", "tiles", "sheet"))
        if kind == "tiles":
            mat, top = Material("roof_tiles"), h + 1.5
            x0, x1, z0, z1 = x - w / 2 - .3, x + w / 2 + .3, z - d / 2 - .3, z + d / 2 + .3
            b.quad(mat, (x1, top, z), (x0, top, z), (x0, h, z0), (x1, h, z0), (0, 0, w / 2.5, d / 5))
            b.quad(mat, (x0, top, z), (x1, top, z), (x1, h, z1), (x0, h, z1), (0, 0, w / 2.5, d / 5))
            for gx, n in ((x - w / 2, -1), (x + w / 2, 1)):
                b.add(Material("brick"), [(gx, h, z - d / 2), (gx, h, z + d / 2), (gx, top - .12, z)],
                      [(n, 0, 0)] * 3, [(0, 1), (d / 2.5, 1), (d / 5, 0)])
            return
        mat = Material("roof_sheet" if kind == "sheet" else "concrete", metal=0.4 if kind == "sheet" else 0.0)
        b.quad(mat, (x - w / 2, h + .02, z - d / 2), (x + w / 2, h + .02, z - d / 2),
               (x + w / 2, h + .02, z + d / 2), (x - w / 2, h + .02, z + d / 2), (0, 0, w / 3, d / 3))
        for px, pz, sx, sz in ((x, z - d / 2, w, .2), (x, z + d / 2, w, .2),
                               (x - w / 2, z, .2, d), (x + w / 2, z, .2, d)):
            b.box(Material("concrete"), (px, h + .3, pz), (sx, .6, sz))
        # طبق الدش وخزان المياه
        dx, dz = x + rng.uniform(-w / 4, w / 4), z + rng.uniform(-d / 4, d / 4)
        b.tube(Material("gun_metal", metal=0.6), (dx, h, dz), (dx, h + .9, dz), .035, seg=7)
        dish = mat_chain(mat_translate(dx, h + 1.0, dz), mat_rot_y(rng.uniform(0, TAU)), mat_rot_x(-.55))
        b.superellipsoid(Material("concrete", (1.3, 1.3, 1.3, 1.0)), (0, 0, 0), (.46, .46, .06), matrix=dish)
        b.tube(Material("gun_plastic"), (0, -.4, .05), (0, 0, .48), .014, seg=6, matrix=dish)
        b.tube(Material("barrel_blue"), (x - w / 4, h, z - d / 4), (x - w / 4, h + 1.1, z - d / 4), .55, seg=14)

    # ---------- أعمدة الإنارة واللافتات ----------
    def build_street_items(self):
        rx, rz = self.road_x, self.road_z
        iron = Material("gun_metal", (0.9, 0.95, 1.0, 1.0), metal=0.6)
        for a in range(-36, 37, 18):
            for x, z, dx, dz in ((rx + 5.4, a, -1, 0), (a, rz - 5.4, 0, 1)):
                if not self.is_free(x - .2, z - .2, x + .2, z + .2, 0.1):
                    continue
                b = self.builder(x, z)
                b.tube(iron, (x, 0, z), (x, 5.2, z), .11, .075)
                b.tube(iron, (x, 5.15, z), (x + dx * 1.2, 5.4, z + dz * 1.2), .05)
                b.superellipsoid(iron, (x + dx * 1.3, 5.36, z + dz * 1.3), (.22, .11, .22), .5, 1.0)
                b.superellipsoid(Material("glass_lit", emissive=0.5), (x + dx * 1.3, 5.27, z + dz * 1.3),
                                 (.14, .05, .14))
                self.add_collider(x, z, .28, .28, 5.2, "metal", False)
        for sx, sz, tex in ((rx - 5.6, rz - 7, "barrel_red"), (rx + 5.6, rz + 7, "barrel_blue")):
            if self.is_free(sx - .2, sz - .2, sx + .2, sz + .2, 0.1):
                b = self.builder(sx, sz)
                b.tube(iron, (sx, 0, sz), (sx, 2.4, sz), .05)
                b.tube(Material(tex), (sx, 2.6, sz - .03), (sx, 2.6, sz + .03), .42, seg=8)
                b.box(Material("concrete", (1.4, 1.4, 1.4, 1.0)), (sx, 2.6, sz), (.5, .11, .08))
                self.add_collider(sx, sz, .16, .16, 3.0, "metal", False)

    # ---------- السواتر: حواجز وأكياس وصناديق وبراميل وسيارات ----------
    def build_cover(self):
        rng = self.rng
        sizes = {"barrier": (2.2, .7), "sandbags": (2.8, .8), "crates": (2.0, 1.2),
                 "barrels": (1.5, 1.5), "car": (4.4, 2.1)}
        kinds = list(sizes) * 9
        rng.shuffle(kinds)
        for kind in kinds:
            for _ in range(40):
                w, d = sizes[kind]
                turned = rng.random() < 0.5 and kind != "barrels"
                if turned:
                    w, d = d, w
                if rng.random() < 0.6:
                    if rng.random() < 0.5:
                        x, z = self.road_x + rng.uniform(-6, 6), rng.uniform(-32, 40)
                    else:
                        x, z = rng.uniform(-40, 40), self.road_z + rng.uniform(-6, 6)
                else:
                    x, z = rng.uniform(-40, 40), rng.uniform(-32, 40)
                if not self.is_free(x - w / 2, z - d / 2, x + w / 2, z + d / 2, 0.7):
                    continue
                m = mat_chain(mat_translate(x, 0, z), mat_rot_y(math.pi / 2 if turned else 0.0))
                height, surface = getattr(self, "make_" + kind)(self.builder(x, z), m)
                self.add_collider(x, z, w, d, height, surface, height > 1.3)
                for side in (-1, 1):
                    self.cover_points.append((x, z + side * (d / 2 + .6)))
                    self.cover_points.append((x + side * (w / 2 + .6), z))
                break

    def make_barrier(self, b, m):
        concrete = Material("concrete")
        b.loft(concrete, [(1.05, 1.08, .14, 0, 0), (.42, 1.1, .19, 0, 0),
                          (.22, 1.1, .32, 0, 0), (0, 1.1, .35, 0, 0)], seg=16, squareness=0.2, matrix=m)
        for x in (-.7, 0, .7):
            b.box(Material("barrel_red"), (x, .75, .175), (.3, .2, .02), m)
        return 1.05, "concrete"

    def make_sandbags(self, b, m):
        bag = Material("sandbag")
        for row in range(4):
            count = 4 if row % 2 == 0 else 3
            for i in range(count):
                x = (i - (count - 1) / 2) * .68 + self.rng.uniform(-.03, .03)
                t = mat_chain(m, mat_translate(x, .13 + row * .235, self.rng.uniform(-.05, .05)),
                              mat_rot_y(self.rng.uniform(-.1, .1)))
                b.superellipsoid(bag, (0, 0, 0), (.36, .135 + self.rng.uniform(-.015, .025), .24),
                                 .65, .55, seg=12, rings=8, matrix=t)
        return 1.05, "sand"

    def make_crates(self, b, m):
        wood, edge = Material("wood"), Material("wood", (0.65, 0.55, 0.45, 1.0))
        tall = self.rng.random() < 0.4
        crates = [(-.45, .5, 0, 1.0), (.52, .4, .05, .8)] + ([(-.4, 1.35, 0, .7)] if tall else [])
        for x, y, z, s in crates:
            b.box(wood, (x, y, z), (s - .06, s - .06, s - .06), m, uv_per_meter=1.0)
            h = s / 2 - .035
            for a in (-h, h):
                for c in (-h, h):
                    b.box(edge, (x, y + a, z + c), (s, .075, .075), m)
                    b.box(edge, (x + a, y, z + c), (.075, s, .075), m)
                    b.box(edge, (x + a, y + c, z), (.075, .075, s), m)
        return (1.7 if tall else 1.0), "wood"

    def make_barrels(self, b, m):
        for x, z in ((-.38, -.3), (.4, -.25), (0, .38)):
            mat = Material(self.rng.choice(("barrel_red", "barrel_blue")), metal=0.45)
            b.tube(mat, (x, 0, z), (x, 1.05, z), .34, seg=16, matrix=m)
            for y in (.02, .35, .7, 1.04):
                b.tube(mat, (x, y - .02, z), (x, y + .02, z), .365, seg=16, matrix=m, caps=False)
            b.tube(Material("gun_metal", metal=0.8), (x + .15, 1.05, z), (x + .15, 1.09, z), .06, matrix=m)
        return 1.08, "metal"

    def make_car(self, b, m):
        paint = Material(self.rng.choice(("barrel_red", "barrel_blue", "tank")), metal=0.55, uv_scale=(2, 1))
        black, chrome = Material("gun_plastic"), Material("gun_metal", metal=0.9)
        b.superellipsoid(paint, (0, .68, 0), (2.1, .34, .93), .3, .22, seg=28, rings=12, matrix=m)
        b.superellipsoid(paint, (-.25, 1.52, 0), (.98, .09, .8), .4, .35, matrix=m)
        for x0, x1 in ((.95, .65), (-1.45, -1.15), (-.25, -.25)):
            for z in (-.77, .77):
                b.tube(paint, (x0, .95, z), (x1, 1.52, z), .055, matrix=m)
        glass = Material("glass_broken", metal=0.3)
        b.quad(glass, (.66, 1.49, -.74), (.66, 1.49, .74), (.94, 1.0, .77), (.94, 1.0, -.77), matrix=m)
        b.quad(glass, (-1.16, 1.49, .74), (-1.16, 1.49, -.74), (-1.44, 1.0, -.77), (-1.44, 1.0, .77), matrix=m)
        for x in (-1.35, 1.35):
            for side in (-1, 1):
                b.tube(black, (x, .4, side * .76), (x, .4, side * 1.02), .41, seg=18, matrix=m)
                b.tube(chrome, (x, .4, side * 1.02), (x, .4, side * 1.04), .22, seg=12, matrix=m)
        for side in (-.6, .6):
            b.superellipsoid(Material("glass", emissive=0.15), (2.08, .72, side), (.05, .1, .17), matrix=m)
            b.box(Material("barrel_red"), (-2.09, .72, side), (.04, .14, .26), m)
        for x in (-2.12, 2.12):
            b.superellipsoid(chrome, (x, .48, 0), (.09, .09, .92), .3, .3, matrix=m)
        return 1.6, "metal"

    # ---------- الشجر ----------
    def build_trees(self):
        rng, planted = self.rng, 0
        for _ in range(500):
            if planted >= 26:
                break
            x, z = rng.uniform(-41, 41), rng.uniform(-41, 41)
            if abs(x - self.road_x) < 6 or abs(z - self.road_z) < 6:
                continue
            if not self.is_free(x - .5, z - .5, x + .5, z + .5, 1.0):
                continue
            planted += 1
            b = self.builder(x, z)
            trunk_h = rng.uniform(1.9, 3.3)
            top = vec3(x + rng.uniform(-.3, .3), trunk_h, z + rng.uniform(-.3, .3))
            radius = rng.uniform(.18, .3)
            bark = Material("bark", uv_scale=(1.0, 0.6))
            b.tube(bark, (x, 0, z), top, radius * 1.15, radius * .7, seg=12)
            tips = []
            self.grow_branch(b, bark, top, vec3(0, 1, 0), trunk_h * .65, radius * .68, 3, tips)
            self.add_collider(x, z, radius * 2, radius * 2, trunk_h, "bark", False)
            if rng.random() > 0.14:
                self.add_foliage(x, z, tips)

    def grow_branch(self, b, bark, start, direction, length, radius, depth, tips):
        rng = self.rng
        for i in range(3):
            ang = i * TAU / 3 + rng.uniform(-.6, .6)
            spread = rng.uniform(.55, .95)
            d = normalize(direction + vec3(math.cos(ang) * spread, rng.uniform(-.1, .35), math.sin(ang) * spread))
            end = start + d * length * rng.uniform(.75, 1.1)
            b.tube(bark, start, end, radius, radius * .55, seg=max(5, depth * 3), caps=False)
            if depth > 1:
                self.grow_branch(b, bark, end, d, length * .68, radius * .55, depth - 1, tips)
            else:
                tips.append(end)

    def add_foliage(self, x, z, tips):
        rng = self.rng
        items = self.leaf_items.setdefault(self.chunk_key(x, z), [])
        per_tip = max(2, int(11 * self.preset["leaves"]))
        boost = 1.0 / math.sqrt(max(self.preset["leaves"], .3))
        for tip in tips:
            for _ in range(per_tip):
                p = tip + vec3(rng.uniform(-.55, .55), rng.uniform(-.35, .5), rng.uniform(-.55, .55))
                s = rng.uniform(.55, .9) * boost
                m = mat_chain(mat_translate(*p), mat_rot_y(rng.uniform(0, TAU)),
                              mat_rot_x(rng.uniform(-1.2, 1.2)), mat_scale(s, s, s))
                g = rng.uniform(.8, 1.15)
                items.append((m, (g, g, g * .92, 1.0)))

    # ---------- العشب والحجارة ----------
    def scatter_ground_detail(self):
        rng = self.rng
        solids = list(self.colliders)
        for i in range(int(3200 * self.preset["grass"])):
            if i % 2 and solids:
                c = rng.choice(solids)
                x = rng.uniform(c.x0 - .7, c.x1 + .7)
                z = rng.choice((c.z0 - rng.uniform(.05, .6), c.z1 + rng.uniform(.05, .6)))
            else:
                x, z = rng.uniform(-44, 44), rng.uniform(-44, 44)
            if abs(x - self.road_x) < 6.2 or abs(z - self.road_z) < 6.2:
                continue
            s = rng.uniform(.6, 1.4)
            m = mat_chain(mat_translate(x, 0, z), mat_rot_y(rng.uniform(0, TAU)), mat_scale(s, s, s))
            if rng.random() < 0.9:
                self.grass_items.setdefault(self.chunk_key(x, z), []).append(
                    (m, (rng.uniform(.8, 1.2), rng.uniform(.85, 1.15), 1.0, 1.0)))
            else:
                self.stone_items.setdefault(self.chunk_key(x, z), []).append((m, (1.0, 1.0, 1.0, 1.0)))

    @staticmethod
    def grass_vertices():
        verts = []
        for i in range(9):
            ang = i * 2.4
            r = .03 + .018 * i
            x, z = math.cos(ang) * r, math.sin(ang) * r
            sx, sz = -math.sin(ang) * .014, math.cos(ang) * .014
            tip = (x * 2.2, .16 + (i % 4) * .045, z * 2.2)
            for p, uv in (((x - sx, 0, z - sz), (0, 1)), ((x + sx, 0, z + sz), (.1, 1)), (tip, (.05, 0))):
                verts.append([*p, math.cos(ang) * .3, .9, math.sin(ang) * .3, *uv])
        return np.array(verts, np.float32)

    # ---------- التصادم والمسارات ----------
    def bake_collision(self):
        self.bmin = np.array([(c.x0, 0.0, c.z0) for c in self.colliders], np.float32)
        self.bmax = np.array([(c.x1, c.height, c.z1) for c in self.colliders], np.float32)
        self.sight_mask = np.array([c.blocks_sight for c in self.colliders], bool)
        self.nav = self.make_nav(0.4)
        self.nav_wide = self.make_nav(1.5)

    def make_nav(self, inflate):
        centers = -MAP_HALF + (np.arange(NAV_N) + 0.5) * NAV_CELL
        grid = np.zeros((NAV_N, NAV_N), bool)
        for c in self.colliders:
            if c.height > 0.6:
                xs = (centers > c.x0 - inflate) & (centers < c.x1 + inflate)
                zs = (centers > c.z0 - inflate) & (centers < c.z1 + inflate)
                grid[np.ix_(zs, xs)] = True
        return grid

    def to_cell(self, pos):
        col = min(NAV_N - 1, max(0, int((pos[0] + MAP_HALF) / NAV_CELL)))
        row = min(NAV_N - 1, max(0, int((pos[2] + MAP_HALF) / NAV_CELL)))
        return row, col

    def cell_center(self, cell):
        return vec3(-MAP_HALF + (cell[1] + 0.5) * NAV_CELL, 0, -MAP_HALF + (cell[0] + 0.5) * NAV_CELL)

    def find_path(self, start, goal, wide=False, limit=2500):
        # خوارزمية A* وتعيد أقرب نقطة ممكنة إذا تعذر الوصول
        grid = self.nav_wide if wide else self.nav
        a, z = self.to_cell(start), self.to_cell(goal)

        def heuristic(c):
            return math.hypot(c[0] - z[0], c[1] - z[1])

        frontier = [(heuristic(a), 0.0, a)]
        parent, cost = {a: None}, {a: 0.0}
        best, visited = a, 0
        while frontier and visited < limit:
            _, g, cur = heapq.heappop(frontier)
            visited += 1
            if heuristic(cur) < heuristic(best):
                best = cur
            if cur == z:
                break
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
                r, c = cur[0] + dr, cur[1] + dc
                if not (0 <= r < NAV_N and 0 <= c < NAV_N) or grid[r, c]:
                    continue
                if dr and dc and (grid[r, cur[1]] or grid[cur[0], c]):
                    continue
                ng = g + (1.414 if dr and dc else 1.0)
                if ng < cost.get((r, c), 1e9):
                    cost[(r, c)], parent[(r, c)] = ng, cur
                    heapq.heappush(frontier, (ng + heuristic((r, c)), ng, (r, c)))
        path = []
        while best is not None and best != a:
            path.append(self.cell_center(best))
            best = parent[best]
        return path[::-1]

    def resolve_circle(self, pos, radius, feet=0.0):
        # دفع الجسم الدائري خارج الصناديق
        near = np.nonzero((self.bmin[:, 0] < pos[0] + radius) & (self.bmax[:, 0] > pos[0] - radius) &
                          (self.bmin[:, 2] < pos[2] + radius) & (self.bmax[:, 2] > pos[2] - radius) &
                          (self.bmax[:, 1] > feet + 0.25))[0]
        for i in near:
            c = self.colliders[i]
            cx, cz = min(max(pos[0], c.x0), c.x1), min(max(pos[2], c.z0), c.z1)
            dx, dz = pos[0] - cx, pos[2] - cz
            dist = math.hypot(dx, dz)
            if dist > 1e-5:
                if dist < radius:
                    pos[0] += dx / dist * (radius - dist)
                    pos[2] += dz / dist * (radius - dist)
            else:
                pushes = ((pos[0] - c.x0 + radius, 0, -1), (c.x1 - pos[0] + radius, 0, 1),
                          (pos[2] - c.z0 + radius, 2, -1), (c.z1 - pos[2] + radius, 2, 1))
                amount, axis, sign = min(pushes)
                pos[axis] += amount * sign
        limit = MAP_HALF - 0.4 - radius
        pos[0] = min(limit, max(-limit, pos[0]))
        pos[2] = min(limit, max(-limit, pos[2]))
        return pos

    def ground_height(self, pos, radius):
        inside = ((self.bmin[:, 0] < pos[0] + radius * .6) & (self.bmax[:, 0] > pos[0] - radius * .6) &
                  (self.bmin[:, 2] < pos[2] + radius * .6) & (self.bmax[:, 2] > pos[2] - radius * .6) &
                  (self.bmax[:, 1] <= pos[1] + 0.3))
        return float(self.bmax[inside, 1].max()) if inside.any() else 0.0

    def raycast(self, origin, direction, max_dist, sight_only=False):
        # يعيد (المسافة، نوع السطح أو None، النورمال)
        d = np.where(np.abs(direction) < 1e-6, 1e-6, direction)
        t0, t1 = (self.bmin - origin) / d, (self.bmax - origin) / d
        near, far = np.minimum(t0, t1), np.maximum(t0, t1)
        enter, leave = near.max(axis=1), far.min(axis=1)
        hit = (enter <= leave) & (leave > 0) & (enter < max_dist) & (enter > 0)
        if sight_only:
            hit &= self.sight_mask
        best, surface, normal = max_dist, None, vec3(0, 1, 0)
        if hit.any():
            i = int(np.where(hit, enter, np.inf).argmin())
            best, surface = float(enter[i]), self.colliders[i].surface
            axis = int(near[i].argmax())
            normal = vec3()
            normal[axis] = -math.copysign(1.0, d[axis])
        if direction[1] < -1e-5:
            t = -origin[1] / direction[1]
            if 0 < t < best:
                best, surface, normal = float(t), "dirt", vec3(0, 1, 0)
        return best, surface, normal

    def line_of_sight(self, a, b):
        delta = b - a
        dist = float(np.linalg.norm(delta))
        if dist < 0.01:
            return True
        return self.raycast(a, delta / dist, dist, sight_only=True)[1] is None

    # ---------- نقاط ظهور الأعداء والدبابات ----------
    def place_spawns(self):
        rng = self.rng
        reach = {self.to_cell(self.player_start)}
        stack = list(reach)
        while stack:
            r, c = stack.pop()
            for nr, nc in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
                if 0 <= nr < NAV_N and 0 <= nc < NAV_N and (nr, nc) not in reach and not self.nav[nr, nc]:
                    reach.add((nr, nc))
                    stack.append((nr, nc))
        cells = [self.cell_center(c) for c in sorted(reach)]
        far = [p for p in cells if p[2] > -18]
        rng.shuffle(far)
        for p in far:
            if len(self.enemy_spawns) >= self.info.enemy_count:
                break
            if all(np.linalg.norm(p - q) > 4.0 for q in self.enemy_spawns):
                self.enemy_spawns.append(p)
        roads = [p for p in far if not self.nav_wide[self.to_cell(p)] and p[2] > -5 and
                 (abs(p[0] - self.road_x) < 3 or abs(p[2] - self.road_z) < 3)]
        for p in roads:
            if len(self.tank_spawns) >= self.info.tank_count:
                break
            if all(np.linalg.norm(p - q) > 14.0 for q in self.tank_spawns):
                self.tank_spawns.append(p)

    # ---------- تجميع الشبكات ----------
    def finalize(self):
        card = MeshBuilder()
        leaf_mat = Material("leaves", bump=0.8)
        card.quad(leaf_mat, (-.5, .5, 0), (.5, .5, 0), (.5, -.5, 0), (-.5, -.5, 0), (0, 0, .55, .55))
        leaf_data = np.vstack(card.groups[leaf_mat])
        stone = MeshBuilder()
        stone_mat = Material("concrete", (0.85, 0.8, 0.72, 1.0))
        stone.superellipsoid(stone_mat, (0, .025, 0), (.09, .055, .07), .8, .8, seg=7, rings=5)
        stone_data = np.vstack(stone.groups[stone_mat])
        keys = set(self.builders) | set(self.leaf_items) | set(self.grass_items) | set(self.stone_items)
        for key in sorted(keys):
            center = vec3(-MAP_HALF + (key[0] + .5) * CHUNK_SIZE, 4.0, -MAP_HALF + (key[1] + .5) * CHUNK_SIZE)
            chunk = {"center": center, "radius": CHUNK_SIZE * 0.95, "model": None, "instances": []}
            if key in self.builders:
                chunk["model"] = self.builders[key].build()
            for items, verts, material, sway, detail in (
                    (self.leaf_items, leaf_data, leaf_mat, 0.07, False),
                    (self.grass_items, self.grass_vertices(), Material("sandbag", (0.45, 0.72, 0.28, 1.0)), 0.04, True),
                    (self.stone_items, stone_data, stone_mat, 0.0, True)):
                if items.get(key):
                    mesh = Mesh(verts)
                    mesh.set_instances([m for m, _ in items[key]], [t for _, t in items[key]])
                    chunk["instances"].append((mesh, material, sway, detail))
            self.chunks.append(chunk)
        self.builders.clear()

    def build_flag(self):
        pole = MeshBuilder()
        metal = Material("gun_metal", (1.8, 1.8, 1.8, 1.0), metal=0.8)
        pole.tube(metal, (0, 0, 0), (0, 7.0, 0), .08, .055)
        pole.superellipsoid(metal, (0, 7.08, 0), (.11, .11, .11))
        pole.tube(Material("concrete"), (0, 0, 0), (0, .25, 0), .45, .35)
        self.pole_model = pole.build()
        cloth = MeshBuilder()
        red, white_mat = Material("sandbag", (1.25, 0.25, 0.2, 1.0)), Material("sandbag", (1.45, 1.45, 1.5, 1.0))
        for y0, y1, mat in ((0.0, -0.55, red), (-0.55, -1.05, white_mat), (-1.05, -1.6, red)):
            xs = np.linspace(0.05, 2.5, 25)
            ys = np.linspace(y0, y1, 6)
            gx, gy = np.meshgrid(xs, ys)
            points = np.stack([gx, gy, np.zeros_like(gx)], axis=-1)
            normals = np.zeros_like(points)
            normals[..., 2] = 1.0
            cloth.grid(mat, points, normals, np.stack([(gx - .05) / 2.45, -gy / 1.6], axis=-1))
        self.flag_model = cloth.build()
        ring = MeshBuilder()
        glow = Material("concrete", (1.6, 1.3, 0.3, 1.0), emissive=1.6)
        for i in range(40):
            a, c = i / 40 * TAU, (i + .7) / 40 * TAU
            pts = [(math.cos(t) * r, .06, math.sin(t) * r) for t, r in ((a, 2.3), (c, 2.3), (c, 1.95), (a, 1.95))]
            ring.quad(glow, *pts)
        self.ring_model = ring.build()

    # ---------- الرسم ----------
    def draw(self, renderer, frustum, cam_pos, shadow_pass=False):
        for chunk in self.chunks:
            center, radius = chunk["center"], chunk["radius"]
            if not frustum.sphere_visible(center, radius):
                continue
            dist = math.hypot(center[0] - cam_pos[0], center[2] - cam_pos[2])
            if dist - radius > self.preset["view_dist"]:
                continue
            if chunk["model"] is not None:
                renderer.draw_model(chunk["model"])
            for mesh, material, sway, detail in chunk["instances"]:
                if detail and (shadow_pass or dist - radius * 0.7 > self.preset["detail_dist"]):
                    continue
                renderer.draw(mesh, material, sway=sway)
        x, z = float(self.flag_pos[0]), float(self.flag_pos[2])
        renderer.draw_model(self.pole_model, mat_translate(x, 0, z))
        for mesh, material in self.flag_model.parts:
            renderer.draw(mesh, material, mat_translate(x, 6.9, z), flag=True)
        if not shadow_pass:
            renderer.draw_model(self.ring_model, mat_translate(x, 0, z))

    def release(self):
        for chunk in self.chunks:
            if chunk["model"] is not None:
                chunk["model"].release()
            for mesh, _, _, _ in chunk["instances"]:
                mesh.release()
        for model in (self.pole_model, self.flag_model, self.ring_model):
            model.release()
        self.chunks.clear()

# ============================================================
# العظام: حل المفصلين (IK) ومصفوفة العظمة
# ============================================================
def solve_ik(root, target, len_a, len_b, pole):
    # يعيد موضع المفصل الأوسط والطرف
    delta = target - root
    dist = float(np.linalg.norm(delta))
    axis = delta / dist if dist > 1e-5 else vec3(0, -1, 0)
    dist = min(len_a + len_b - 0.002, max(abs(len_a - len_b) + 0.02, dist))
    along = (len_a * len_a - len_b * len_b + dist * dist) / (2.0 * dist)
    out = math.sqrt(max(0.0, len_a * len_a - along * along))
    bend = normalize(pole - axis * float(np.dot(pole, axis)))
    return root + axis * along + bend * out, root + axis * dist


def bone_matrix(start, end, hint):
    # المحور -Y المحلي يشير من البداية إلى النهاية
    y = normalize(start - end)
    z = normalize(hint - y * float(np.dot(hint, y)))
    m = mat_identity()
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = np.cross(y, z), y, z, start
    return m


def transform_point(m, p):
    return m[:3, :3] @ p + m[:3, 3]


def ease(t):
    t = min(1.0, max(0.0, t))
    return t * t * (3.0 - 2.0 * t)


def approach(value, target, rate, dt):
    return value + (target - value) * (1.0 - math.exp(-rate * dt))


def angle_diff(a, b):
    return (a - b + math.pi) % TAU - math.pi


def forward_from(yaw, pitch=0.0):
    c = math.cos(pitch)
    return vec3(math.sin(yaw) * c, math.sin(pitch), math.cos(yaw) * c)


# ============================================================
# طلقة خارجة من سلاح (يعالجها نظام الرصاص)
# ============================================================
@dataclass
class Shot:
    origin: np.ndarray
    direction: np.ndarray
    muzzle: np.ndarray
    damage: float
    max_range: float
    from_player: bool
    weapon: str


# ============================================================
# حالة السلاح: الطلقات والتبريد وإعادة التلقيم
# ============================================================
class Weapon:
    def __init__(self, key, infinite=False):
        self.spec = WEAPONS[key]
        self.ammo = self.spec.mag
        self.reserve = self.spec.reserve
        self.cooldown = 0.0
        self.reload_t = -1.0
        self.infinite = infinite

    @property
    def reloading(self):
        return self.reload_t >= 0.0

    def progress(self):
        return self.reload_t / self.spec.reload_time if self.reloading else -1.0

    def start_reload(self):
        if self.reloading or self.ammo >= self.spec.mag or (self.reserve <= 0 and not self.infinite):
            return False
        self.reload_t = 0.0
        return True

    def cancel_reload(self):
        self.reload_t = -1.0

    def fire(self):
        if self.cooldown > 0 or self.reloading or self.ammo <= 0:
            return False
        self.ammo -= 1
        self.cooldown = 1.0 / self.spec.fire_rate
        return True

    def update(self, dt):
        # يعيد أسماء أصوات مراحل التلقيم التي حان وقتها
        self.cooldown = max(0.0, self.cooldown - dt)
        events = []
        if not self.reloading:
            return events
        before = self.progress()
        self.reload_t += dt
        after = self.progress()
        for moment, sound in ((0.16, "reload_out"), (0.68, "reload_in"), (0.82, "reload_slide")):
            if before < moment <= after:
                events.append(sound)
        if after >= 1.0:
            need = self.spec.mag - self.ammo
            take = need if self.infinite else min(need, self.reserve)
            self.ammo += take
            if not self.infinite:
                self.reserve -= take
            self.reload_t = -1.0
        return events


# ============================================================
# الجسم البشري المتحرك (أساس اللاعب والعدو)
# ============================================================
class Humanoid:
    RADIUS = 0.35

    def __init__(self, model, pos, yaw=0.0):
        self.model = model
        self.pos = np.array(pos, np.float32)
        self.yaw = yaw
        self.aim_pitch = 0.0
        self.velocity = vec3()
        self.vel_y = 0.0
        self.grounded = True
        self.crouching = False
        self.crouch = 0.0
        self.aim = 0.0
        self.run = 0.0
        self.move_amount = 0.0
        self.phase = random.random()
        self.clock = random.random() * 10.0
        self.recoil = 0.0
        self.hit_time = 0.0
        self.hit_local = vec3()
        self.land_time = 0.0
        self.dead = False
        self.death_time = 0.0
        self.fall_sign = -1.0
        self.celebrating = False
        self.events = []  # أحداث يقرأها نظام المؤثرات
        self.weapon = None

    def forward(self):
        return forward_from(self.yaw)

    def right(self):
        return vec3(-math.cos(self.yaw), 0, math.sin(self.yaw))

    def eye_position(self):
        return self.pos + vec3(0, 1.65 - 0.55 * self.crouch, 0)

    def hit_boxes(self):
        # كرات الإصابة: (المركز، نصف القطر، مضاعف الضرر)
        drop = 0.45 * self.crouch
        return [(self.pos + vec3(0, 1.72 - drop, 0), 0.16, 2.2),
                (self.pos + vec3(0, 1.30 - drop, 0), 0.31, 1.0),
                (self.pos + vec3(0, 0.90 - drop * .7, 0), 0.27, 0.9),
                (self.pos + vec3(0, 0.40, 0), 0.25, 0.7)]

    def react_hit(self, direction):
        self.hit_time = 0.25
        local = mat_rot_y(-self.yaw)[:3, :3] @ direction
        self.hit_local = local.astype(np.float32)

    def die(self, direction):
        if self.dead:
            return
        self.dead = True
        self.death_time = 0.0
        self.fall_sign = 1.0 if float(np.dot(direction, self.forward())) > 0 else -1.0
        self.velocity = vec3()

    def kick(self, amount):
        self.recoil = min(1.6, self.recoil + amount * 0.3)

    def physics(self, dt, world):
        new = self.pos + self.velocity * dt
        self.vel_y -= GRAVITY * dt
        new[1] = self.pos[1] + self.vel_y * dt
        world.resolve_circle(new, self.RADIUS, float(self.pos[1]))
        floor = world.ground_height(np.array([new[0], self.pos[1], new[2]]), self.RADIUS)
        if new[1] <= floor and self.vel_y <= 0:
            if not self.grounded and self.vel_y < -3.0:
                self.land_time = 0.28
                self.events.append(("land", new.copy()))
            new[1], self.vel_y, self.grounded = floor, 0.0, True
        else:
            self.grounded = False
        self.pos = new

    def animate(self, dt):
        speed = math.hypot(self.velocity[0], self.velocity[2])
        self.clock += dt
        self.move_amount = approach(self.move_amount, min(1.0, speed / 2.0), 10, dt)
        self.run = approach(self.run, ease((speed - 3.2) / 2.0), 8, dt)
        self.crouch = approach(self.crouch, 1.0 if self.crouching else 0.0, 11, dt)
        self.recoil = approach(self.recoil, 0.0, 12, dt)
        self.hit_time = max(0.0, self.hit_time - dt)
        self.land_time = max(0.0, self.land_time - dt)
        if self.dead:
            self.death_time += dt
            return
        if self.grounded and speed > 0.25:
            # طول الدورة يربط الخطوة بالمسافة فلا تنزلق القدم
            before = self.phase
            self.phase += speed * dt / self.stride()
            if int(before * 2) != int(self.phase * 2):
                self.events.append(("step", self.pos.copy()))
            self.phase %= 1.0

    def stride(self):
        return 1.3 + 0.5 * self.run - 0.3 * self.crouch

    # ---------- حساب وضعية كل أجزاء الجسم ----------
    def foot_target(self, side, move_dir):
        x = side * (0.12 + 0.05 * self.crouch)
        foot = vec3(x, 0.09, 0.0)
        if not self.grounded:
            foot[1] = 0.30 + (0.14 if side > 0 else 0.0)
            foot[2] = 0.14 if side > 0 else -0.12
            return foot
        p = (self.phase + (0.0 if side > 0 else 0.5)) % 1.0
        cycle = self.stride()
        if p < 0.5:
            offset, lift = cycle * (0.25 - p), 0.0
        else:
            q = (p - 0.5) * 2.0
            offset = cycle * (-0.25 + 0.5 * q)
            lift = math.sin(math.pi * q) * (0.11 + 0.17 * self.run - 0.05 * self.crouch)
        foot += move_dir * offset * self.move_amount
        foot[1] += lift * self.move_amount
        # وقفة التصويب: قدم متقدمة وأخرى متأخرة
        foot[2] += (0.13 if side > 0 else -0.13) * (1.0 - self.move_amount)
        return foot

    def reload_hand(self, p, weapon_m, chest_m, model):
        # مراحل يد التلقيم: المقدمة، المخزن، الحزام، التركيب، السحب
        at = lambda v: transform_point(weapon_m, v)
        support = at(model.support + vec3(.05, -.02, -.02))
        mag = at(model.mag_home + vec3(.02, -.04, 0))
        pulled = at(model.mag_home + vec3(.05, -.22, -.02))
        belt = transform_point(chest_m, vec3(.17, .02, .17))
        slide = at(vec3(.06, .08, .0))
        slide_back = at(vec3(.06, .08, -.11))
        keys = [(0.0, support), (0.14, mag), (0.28, pulled), (0.45, belt), (0.58, belt),
                (0.70, mag), (0.76, mag), (0.82, slide), (0.90, slide_back), (1.0, support)]
        for (t0, a), (t1, b) in zip(keys, keys[1:]):
            if t0 <= p <= t1:
                return a + (b - a) * ease((p - t0) / (t1 - t0))
        return support

    def pose(self, weapon_models):
        o = self.model.outfit
        parts = []
        speed = math.hypot(self.velocity[0], self.velocity[2])
        move_dir = vec3(0, 0, 1)
        if speed > 0.1:
            move_dir = (mat_rot_y(-self.yaw)[:3, :3] @ (self.velocity / speed)).astype(np.float32)
        breath = math.sin(self.clock * 2.1)
        bob = abs(math.sin(self.phase * TAU)) * (0.025 + 0.04 * self.run) * self.move_amount
        landing = math.sin(math.pi * self.land_time / 0.28) * 0.16 if self.land_time > 0 else 0.0
        hip_y = 0.93 - 0.06 * self.run - 0.36 * self.crouch - landing + bob
        lean = 0.26 * self.run * move_dir[2] + 0.34 * self.crouch
        sway_z = -0.10 * self.run * move_dir[0]
        if self.hit_time > 0:
            k = math.sin(math.pi * self.hit_time / 0.25) * 0.22
            lean += float(self.hit_local[2]) * k
            sway_z -= float(self.hit_local[0]) * k
        dance = self.celebrating and not self.dead
        dance_x = math.sin(self.clock * 6.0) * 0.12 if dance else 0.0
        if dance:
            hip_y -= abs(math.sin(self.clock * 6.0)) * 0.1
            sway_z += math.sin(self.clock * 6.0) * 0.2

        base = mat_chain(mat_translate(*self.pos), mat_rot_y(self.yaw),
                         mat_scale(o.height, o.height, o.height))
        root = base
        fall = 0.0
        if self.dead:
            fall = min(1.0, (self.death_time / 0.75) ** 2)
            bounce = math.sin(min(1.0, max(0.0, self.death_time - 0.75) / 0.25) * math.pi) * 0.05
            angle = self.fall_sign * (fall * math.pi / 2 - bounce)
            root = mat_chain(base, mat_translate(0, 0.14 * fall, 0), mat_rot_x(angle))
            hip_y -= 0.04 * fall

        pelvis_m = mat_chain(mat_translate(dance_x, hip_y, 0), mat_rot_z(sway_z * 0.4))
        chest_m = mat_chain(mat_translate(dance_x, hip_y, 0), mat_rot_z(sway_z), mat_rot_x(lean))
        twist = 0.0 if (self.dead or dance) else -0.45 * (1.0 - 0.7 * self.run)
        torso_m = mat_chain(chest_m, mat_rot_y(twist), mat_scale(1.0, 1.0 + 0.008 * breath, 1.0))
        head_pitch = 0.0 if self.dead else -self.aim_pitch * 0.55 - lean * 0.7
        head_m = mat_chain(torso_m, mat_translate(0, 0.63, 0), mat_rot_y(-twist), mat_rot_x(head_pitch))
        parts += [("pelvis", pelvis_m), ("torso", torso_m), ("head", head_m)]

        # الرجلان
        for side in (1.0, -1.0):
            hip = transform_point(pelvis_m, vec3(side * 0.095, -0.02, 0))
            if self.dead:
                bend = 0.18 if side > 0 else 0.05
                target = vec3(side * (0.13 + 0.08 * fall), 0.09 + bend * fall, 0.04 * side * fall)
            elif dance:
                lift = max(0.0, math.sin(self.clock * 6.0) * side) * 0.22
                target = vec3(side * 0.17, 0.09 + lift, lift * 0.5)
            else:
                target = self.foot_target(side, move_dir)
            knee, ankle = solve_ik(hip, target, self.model.THIGH, self.model.SHIN, vec3(side * .08, 0, 1))
            parts.append(("thigh", bone_matrix(hip, knee, vec3(0, 0, 1))))
            parts.append(("shin", bone_matrix(knee, ankle, vec3(0, 0, 1))))
            parts.append(("boot", mat_chain(mat_translate(*ankle), mat_rot_y(side * 0.08))))

        # السلاح: من الخاصرة أو مرفوع للعين
        weapon_model = weapon_models[self.weapon.spec.key]
        short = self.weapon.spec.key == "pistol"
        ready = vec3(-0.12, 0.30, 0.30 if short else 0.20)
        aimed = vec3(-0.06, 0.70, 0.48 if short else 0.23)
        anchor = ready + (aimed - ready) * ease(self.aim)
        anchor[1] += breath * 0.006 * (1.0 - self.aim) + math.sin(self.phase * TAU * 2) * 0.014 * self.move_amount
        pivot = vec3(0, 0.52, 0)
        low = self.run * (1.0 - self.aim)
        p = self.weapon.progress()
        tilt = math.sin(math.pi * p) if p >= 0 else 0.0
        weapon_m = mat_chain(
            chest_m, mat_translate(*pivot), mat_rot_x(-self.aim_pitch - lean),
            mat_translate(*(anchor - pivot)), mat_translate(0, 0, -0.075 * self.recoil),
            mat_rot_y(0.55 * low), mat_rot_x(0.35 * low - 0.16 * self.recoil - 0.2 * tilt),
            mat_rot_z(0.45 * tilt))

        hands = []
        if self.dead:
            for side in (1.0, -1.0):
                hands.append(vec3(side * (0.28 + 0.3 * fall), hip_y + 0.02 + 0.35 * fall, 0.04))
        elif dance:
            for side in (1.0, -1.0):
                wave = math.sin(self.clock * 6.0 + side) * 0.14
                hands.append(vec3(side * 0.38 + wave, hip_y + 0.95 + wave * 0.5, 0.08))
        else:
            right = transform_point(weapon_m, vec3(-.02, .0, -.06))
            if p >= 0:
                left = self.reload_hand(p, weapon_m, chest_m, weapon_model)
            else:
                left = transform_point(weapon_m, weapon_model.support + vec3(.05, -.02, -.02))
            hands = [left, right]  # اليسار على +X واليمين على -X

        kickback = vec3(0, 0, -0.03 * self.recoil)
        for side, target in zip((1.0, -1.0), hands):
            shoulder = transform_point(torso_m, vec3(side * 0.205 * o.width, 0.52, 0)) + kickback
            elbow, wrist = solve_ik(shoulder, target, self.model.UPPER_ARM, self.model.FOREARM,
                                    vec3(side * 0.9, -1.0, -0.35))
            parts.append(("upper_arm", bone_matrix(shoulder, elbow, vec3(0, 0, 1))))
            parts.append(("forearm", bone_matrix(elbow, wrist, vec3(0, 0, 1))))
            if self.dead or dance:
                tip = wrist + normalize(wrist - elbow) * 0.1
            elif side < 0:
                tip = transform_point(weapon_m, vec3(0, -.045, .03))
            elif p >= 0:
                tip = wrist + vec3(-.05, .03, .06)
            else:
                tip = transform_point(weapon_m, weapon_model.support + vec3(-.05, -.005, .01))
            # ملاحظة: شبكة hand_l تنحني أصابعها نحو +X فتناسب اليد اليمنى
            mesh_name = "hand_r" if side > 0 else "hand_l"
            parts.append((mesh_name, bone_matrix(wrist, tip, vec3(0, 1, 0))))

        result = [(self.model.parts[name], root @ m) for name, m in parts]

        if self.dead:
            drop = ease(self.death_time / 0.55)
            held = root @ weapon_m
            floor = mat_chain(base, mat_translate(-0.6, 0.04, 0.35), mat_rot_y(0.8), mat_rot_z(math.pi / 2))
            world_weapon = held * (1.0 - drop) + floor * drop if drop < 1.0 else floor
        else:
            world_weapon = root @ weapon_m
        mag_m, action_m = world_weapon, world_weapon
        if p >= 0 and not self.dead:
            if 0.14 <= p <= 0.72:
                grab = transform_point(root, hands[0])
                home = transform_point(world_weapon, weapon_model.mag_home)
                mag_m = mat_translate(*(grab - home)) @ world_weapon
            if 0.82 <= p <= 1.0:
                pull = math.sin(math.pi * (p - 0.82) / 0.18) * 0.09
                action_m = world_weapon @ mat_translate(0, 0, -pull)
        elif self.recoil > 0.05:
            action_m = world_weapon @ mat_translate(0, 0, -0.06 * min(1.0, self.recoil))
        hide_mag = p >= 0 and 0.45 <= p <= 0.55
        if not hide_mag:
            result.append((weapon_model.mag, mag_m))
        result.append((weapon_model.body, world_weapon))
        result.append((weapon_model.action, action_m))
        self.muzzle_world = transform_point(world_weapon, weapon_model.muzzle)
        self.eject_world = transform_point(world_weapon, weapon_model.eject)
        return result

    def draw(self, renderer, weapon_models):
        alpha = 1.0
        if self.dead:
            alpha = min(1.0, max(0.0, (9.0 - self.death_time) / 2.0))
            if alpha <= 0.08:
                return
        for model, matrix in self.pose(weapon_models):
            renderer.draw_model(model, matrix, (1.0, 1.0, 1.0, alpha))


# ============================================================
# الإدخال: لوحة المفاتيح والماوس
# ============================================================
class InputController:
    def __init__(self):
        # نستخدم أكواد الأزرار الفعلية لتعمل اللعبة مع لوحة المفاتيح العربية
        self.held = set()
        self.pressed = set()
        self.buttons = set()
        self.clicked = set()
        self.wheel = 0
        self.dx = 0
        self.dy = 0
        self.captured = False
        self.quit_requested = False
        self.mouse_pos = (0, 0)

    def capture(self, state):
        self.captured = state
        pygame.mouse.set_visible(not state)
        pygame.event.set_grab(state)
        pygame.mouse.get_rel()
        self.buttons.clear()
        self.clicked.clear()

    def poll(self, in_game):
        self.pressed.clear()
        self.clicked.clear()
        self.wheel = 0
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.quit_requested = True
            elif event.type == pygame.KEYDOWN:
                self.held.add(event.scancode)
                self.pressed.add(event.scancode)
                # دوسة واحدة على Ctrl تبدل حالة الماوس
                if in_game and event.scancode in (pygame.KSCAN_LCTRL, pygame.KSCAN_RCTRL):
                    self.capture(not self.captured)
            elif event.type == pygame.KEYUP:
                self.held.discard(event.scancode)
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button in (1, 3):
                self.buttons.add(event.button)
                self.clicked.add(event.button)
            elif event.type == pygame.MOUSEBUTTONUP:
                self.buttons.discard(event.button)
            elif event.type == pygame.MOUSEWHEEL:
                self.wheel += event.y
            elif event.type == pygame.WINDOWFOCUSLOST:
                self.held.clear()
                self.buttons.clear()
        self.mouse_pos = pygame.mouse.get_pos()
        rel = pygame.mouse.get_rel()
        self.dx, self.dy = rel if self.captured else (0, 0)

    def down(self, *codes):
        return any(code in self.held for code in codes)

    def tapped(self, *codes):
        return any(code in self.pressed for code in codes)


# ============================================================
# الكاميرا فوق الكتف
# ============================================================
class Camera:
    def __init__(self, yaw=0.0):
        self.yaw = yaw
        self.pitch = -0.08
        self.side = 1.0
        self.side_blend = 1.0
        self.distance = 3.4
        self.fov = 70.0
        self.trauma = 0.0
        self.eye = vec3()
        self.target = vec3()
        self.forward = forward_from(yaw)
        self.orbit = 0.0

    def add_shake(self, amount):
        self.trauma = min(1.0, self.trauma + amount)

    def rotate(self, dx, dy, sensitivity, aiming):
        k = 0.00055 * sensitivity * (0.5 if aiming else 1.0)
        self.yaw = (self.yaw - dx * k) % TAU
        self.pitch = min(1.0, max(-1.1, self.pitch - dy * k))

    def assist(self, targets, dt):
        # يقرب التصويب قليلًا من أقرب عدو داخل مخروط ضيق
        best, best_angle = None, 0.14
        for point in targets:
            delta = point - self.eye
            dist = float(np.linalg.norm(delta))
            if dist < 1.0 or dist > 60.0:
                continue
            angle = math.acos(max(-1.0, min(1.0, float(np.dot(delta / dist, self.forward)))))
            if angle < best_angle:
                best, best_angle = delta / dist, angle
        if best is None:
            return
        k = 1.0 - math.exp(-2.5 * dt)
        self.yaw += angle_diff(math.atan2(best[0], best[2]), self.yaw) * k
        self.pitch += (math.asin(max(-1.0, min(1.0, float(best[1])))) - self.pitch) * k

    def update(self, dt, player, world):
        aiming = player.aim
        scoped = player.weapon.spec.key == "sniper"
        self.fov = approach(self.fov, 70.0 - aiming * (44.0 if scoped else 18.0), 14, dt)
        self.side_blend = approach(self.side_blend, self.side, 10, dt)
        self.trauma = max(0.0, self.trauma - dt * 1.8)
        pivot = player.pos + vec3(0, 1.62 - 0.45 * player.crouch, 0)
        if player.celebrating:
            self.orbit += dt * 0.8
            offset = vec3(math.sin(self.orbit) * 4.0, 0.8, math.cos(self.orbit) * 4.0)
            self.forward = normalize(-offset)
        else:
            self.forward = forward_from(self.yaw, self.pitch)
            right = vec3(-math.cos(self.yaw), 0, math.sin(self.yaw))
            dist = 3.4 - 1.6 * aiming
            shoulder = (0.62 - 0.1 * aiming) * self.side_blend
            offset = right * shoulder + vec3(0, 0.12, 0) - self.forward * dist
        length = float(np.linalg.norm(offset))
        direction = offset / length
        # منع الكاميرا من اختراق الحوائط
        hit, surface, _ = world.raycast(pivot, direction, length + 0.3)
        allowed = max(0.3, min(length, hit - 0.28)) if surface is not None else length
        if allowed < self.distance:
            self.distance = allowed
        else:
            self.distance = approach(self.distance, allowed, 6, dt)
        eye = pivot + direction * self.distance
        eye[1] = max(0.25, eye[1])
        if player.run > 0.2 and player.grounded and not player.celebrating:
            eye[1] += math.sin(player.phase * TAU * 2) * 0.028 * player.run
        if self.trauma > 0:
            power = self.trauma * self.trauma * 0.22
            eye += vec3(random.uniform(-power, power), random.uniform(-power, power),
                        random.uniform(-power, power))
        self.eye = eye
        self.target = pivot if player.celebrating else eye + self.forward * 10.0

    def view_matrix(self):
        return mat_look_at(self.eye, self.target)


# ============================================================
# اللاعب
# ============================================================
class Player(Humanoid):
    def __init__(self, model, pos, character_key, loadout):
        super().__init__(model, pos, 0.0)
        character = CHARACTERS[character_key]
        self.max_health = float(character.health)
        self.health = self.max_health
        self.speed_factor = character.speed
        self.weapons = [Weapon(key) for key in loadout]
        self.slot = 0
        self.weapon = self.weapons[0]
        self.stamina = 100.0
        self.exhausted = False
        self.since_hit = 99.0
        self.damage_flash = 0.0
        self.hip_fire = 0.0
        self.bloom = 0.0
        self.muzzle_world = vec3()
        self.eject_world = vec3()

    def switch(self, slot):
        if slot != self.slot:
            self.weapon.cancel_reload()
            self.slot = slot
            self.weapon = self.weapons[slot]
            self.weapon.cooldown = max(self.weapon.cooldown, 0.3)

    def current_spread(self):
        base = self.weapon.spec.spread * (1.0 + 1.2 * self.move_amount + self.run + self.bloom)
        if not self.grounded:
            base *= 1.8
        return base * (1.0 - 0.6 * self.aim) * (1.0 - 0.25 * self.crouch)

    def take_damage(self, amount, direction, sounds, camera):
        if self.dead or self.celebrating:
            return
        self.health = max(0.0, self.health - amount)
        self.since_hit = 0.0
        self.damage_flash = 1.0
        self.react_hit(direction)
        camera.add_shake(0.25 + amount / 90.0)
        sounds.play("player_hurt")
        if self.health <= 0:
            self.die(direction)

    def update(self, dt, inp, camera, world, sounds, settings, targets):
        self.since_hit += dt
        self.damage_flash = max(0.0, self.damage_flash - dt * 2.0)
        self.bloom = approach(self.bloom, 0.0, 6, dt)
        self.hip_fire = max(0.0, self.hip_fire - dt)
        if self.dead or self.celebrating:
            self.velocity = vec3()
            self.aim = approach(self.aim, 0.0, 10, dt)
            self.physics(dt, world)
            self.animate(dt)
            camera.update(dt, self, world)
            return
        if self.since_hit > 5.0:
            self.health = min(self.max_health, self.health + 6.0 * dt)

        right_held = inp.captured and 3 in inp.buttons
        self.aim = approach(self.aim, 1.0 if (right_held or self.hip_fire > 0) else 0.0, 14, dt)
        camera.rotate(inp.dx, inp.dy, settings["sensitivity"], right_held)
        if settings["aim_assist"] and (right_held or 1 in inp.buttons):
            camera.assist(targets, dt)

        if inp.tapped(pygame.KSCAN_C):
            self.crouching = not self.crouching
        if inp.tapped(pygame.KSCAN_V):
            camera.side = -camera.side
        if inp.tapped(pygame.KSCAN_1):
            self.switch(0)
        if inp.tapped(pygame.KSCAN_2):
            self.switch(1)
        if inp.tapped(pygame.KSCAN_Q) or inp.wheel:
            self.switch(1 - self.slot)

        ahead = int(inp.down(pygame.KSCAN_W)) - int(inp.down(pygame.KSCAN_S))
        strafe = int(inp.down(pygame.KSCAN_D)) - int(inp.down(pygame.KSCAN_A))
        cam_fwd = forward_from(camera.yaw)
        cam_right = vec3(-math.cos(camera.yaw), 0, math.sin(camera.yaw))
        wish = normalize(cam_fwd * ahead + cam_right * strafe)
        moving = ahead != 0 or strafe != 0

        if self.stamina <= 0:
            self.exhausted = True
        elif self.stamina > 25:
            self.exhausted = False
        running = (inp.down(pygame.KSCAN_LSHIFT, pygame.KSCAN_RSHIFT) and moving and ahead >= 0
                   and not right_held and not self.exhausted)
        if running:
            self.crouching = False
            self.stamina = max(0.0, self.stamina - 18.0 * dt)
        else:
            self.stamina = min(100.0, self.stamina + 14.0 * dt)
        speed = 6.0 if running else 3.4
        if self.crouching:
            speed = 1.8
        elif right_held:
            speed = 2.2
        speed *= self.speed_factor * self.weapon.spec.move_speed
        if ahead < 0:
            speed *= 0.8
        k = 1.0 - math.exp(-(12.0 if self.grounded else 2.5) * dt)
        self.velocity += (wish * speed - self.velocity) * k

        if inp.tapped(pygame.KSCAN_SPACE) and self.grounded:
            if self.crouching:
                self.crouching = False
            else:
                self.vel_y = 6.4
                self.grounded = False
                sounds.play("jump")

        # الجسم يتجه مع الكاميرا
        self.yaw += angle_diff(camera.yaw, self.yaw) * (1.0 - math.exp(-18.0 * dt))
        self.aim_pitch = camera.pitch

        for sound in self.weapon.update(dt):
            sounds.play(sound)
        if inp.tapped(pygame.KSCAN_R) and self.weapon.start_reload():
            self.events.append(("reload", self.pos.copy()))

        self.physics(dt, world)
        self.animate(dt)
        camera.update(dt, self, world)
        self.handle_fire(inp, camera, sounds)

    def handle_fire(self, inp, camera, sounds):
        if not inp.captured:
            return
        spec = self.weapon.spec
        clicked = 1 in inp.clicked
        wants = clicked or (spec.auto and 1 in inp.buttons)
        if not wants or self.weapon.reloading:
            return
        if self.weapon.ammo <= 0:
            if clicked:
                sounds.play("empty")
            if self.weapon.start_reload():
                self.events.append(("reload", self.pos.copy()))
            return
        if not self.weapon.fire():
            return
        self.hip_fire = 0.6
        spread = math.radians(self.current_spread())
        # تبدأ الطلقة من خط الكاميرا بمحاذاة اللاعب فتطابق علامة التصويب
        depth = max(0.0, float(np.dot(self.eye_position() - camera.eye, camera.forward)))
        origin = camera.eye + camera.forward * depth
        for _ in range(spec.pellets):
            jitter = vec3(random.gauss(0, 1), random.gauss(0, 1), random.gauss(0, 1)) * (spread * 0.5)
            direction = normalize(camera.forward + jitter)
            self.events.append(("shot", Shot(origin.copy(), direction, self.muzzle_world.copy(),
                                             spec.damage, spec.max_range, True, spec.key)))
        side_velocity = self.right() * random.uniform(1.5, 2.6) + vec3(0, random.uniform(1.5, 2.5), 0)
        self.events.append(("casing", self.eject_world.copy(), side_velocity))
        self.events.append(("muzzle", self.muzzle_world.copy(), camera.forward.copy()))
        self.kick(spec.recoil)
        self.bloom = min(2.0, self.bloom + 0.28 * spec.recoil)
        camera.pitch = min(1.0, camera.pitch + 0.006 * spec.recoil)
        camera.add_shake(0.05 * spec.recoil)
        sounds.play(spec.key)

    def footstep_sound(self, world, sounds):
        x, z = float(self.pos[0]), float(self.pos[2])
        paved = abs(x - world.road_x) < 6 or abs(z - world.road_z) < 6
        sounds.play("step_asphalt" if paved else "step_dirt", volume=0.35 + 0.35 * self.run)
        if not paved and self.run > 0.5:
            self.events.append(("dust", self.pos.copy()))

# ============================================================
# تقاطع الشعاع مع كرات الإصابة: يعيد (المسافة، مضاعف الضرر)
# ============================================================
def ray_body(body, origin, direction, max_dist):
    best = None
    if body.dead:
        return best
    for center, radius, mult in body.hit_boxes():
        offset = center - origin
        along = float(np.dot(offset, direction))
        if along < 0 or along - radius > max_dist:
            continue
        miss_sq = float(np.dot(offset, offset)) - along * along
        if miss_sq > radius * radius:
            continue
        t = along - math.sqrt(radius * radius - miss_sq)
        if 0 <= t <= max_dist and (best is None or t < best[0]):
            best = (t, mult)
    return best


# ============================================================
# أشكال الأعداء (تبنى مرة واحدة وتشترك بينهم)
# ============================================================
def build_enemy_models():
    outfits = [
        Outfit(camo="enemy", head="helmet", vest=(0.55, 0.5, 0.42, 1.0)),
        Outfit(camo="enemy", head="cap", beard=True, width=1.1, vest=(0.4, 0.34, 0.3, 1.0)),
        Outfit(camo="enemy", head="hair", scarf=True, width=0.92, height=1.03,
               skin=(0.86, 0.8, 0.76, 1.0)),
        Outfit(camo="desert", head="helmet", scarf=True, glasses=True, height=0.97,
               vest=(0.5, 0.36, 0.28, 1.0)),
        Outfit(camo="urban", head="hair", beard=True, glasses=True, width=1.06,
               vest=(0.3, 0.26, 0.25, 1.0), skin=(1.08, 1.04, 1.0, 1.0)),
    ]
    return [HumanModel(outfit) for outfit in outfits]


# ============================================================
# العدو وذكاؤه: حراسة، انتباه، قتال، مطاردة
# ============================================================
class Enemy(Humanoid):
    GUARD, ALERT, COMBAT, CHASE = "guard", "alert", "combat", "chase"
    SIGHT_RANGE = 42.0
    FOV_COS = math.cos(math.radians(60))

    def __init__(self, model, pos, info, difficulty, rng):
        super().__init__(model, pos, rng.uniform(0, TAU))
        choices = ["pistol", "smg", "smg"]
        if info.number >= 4:
            choices += ["rifle", "rifle"]
        if info.number >= 10:
            choices.append("shotgun")
        if info.number >= 20:
            choices.append("sniper")
        self.weapon = Weapon(rng.choice(choices), infinite=True)
        self.difficulty = difficulty
        self.health = info.enemy_health * difficulty["health"]
        self.max_health = self.health
        self.accuracy = min(0.92, info.accuracy * difficulty["accuracy"])
        self.reaction = info.reaction * difficulty["reaction"]
        self.state = self.GUARD
        self.home = self.pos.copy()
        self.goal = None
        self.path = []
        self.path_timer = 0.0
        self.sense_timer = rng.random() * 0.2
        self.visible = False
        self.seen_time = 0.0
        self.lost_time = 0.0
        self.last_seen = self.pos.copy()
        self.state_time = rng.uniform(0, 3)
        self.burst = 0
        self.pause = 0.0
        self.strafe_dir = 0.0
        self.strafe_time = 0.0
        self.cover = None
        self.cover_time = 0.0
        self.muzzle_world = vec3()
        self.eject_world = vec3()

    def set_state(self, state):
        if state != self.state:
            self.state = state
            self.state_time = 0.0
            self.path = []
            self.path_timer = 0.0

    def can_see(self, player, world):
        if player.dead:
            return False
        eye = self.eye_position()
        chest = player.pos + vec3(0, 1.3 - 0.5 * player.crouch, 0)
        delta = chest - eye
        dist = float(np.linalg.norm(delta))
        reach = self.SIGHT_RANGE * (0.75 if player.crouching else 1.0)
        if dist > reach:
            return False
        if self.state in (self.GUARD, self.ALERT) and dist > 2.5:
            flat = normalize(vec3(delta[0], 0, delta[2]))
            if float(np.dot(flat, self.forward())) < self.FOV_COS:
                return False
        head = player.eye_position()
        return world.line_of_sight(eye, chest) or world.line_of_sight(eye, head)

    def hear(self, position):
        # سمع إطلاق نار قريب
        if self.dead or self.state == self.COMBAT:
            return
        if float(np.linalg.norm(position - self.pos)) < 28.0:
            self.last_seen = position.copy()
            self.set_state(self.ALERT)

    def take_damage(self, amount, direction):
        if self.dead:
            return False
        self.health -= amount
        self.react_hit(direction)
        if self.health <= 0:
            self.die(direction)
            self.events.append(("sound", "enemy_death", self.pos.copy()))
            return True
        self.events.append(("sound", "enemy_hurt", self.pos.copy()))
        if self.state != self.COMBAT:
            self.last_seen = self.pos - direction * 12.0
            self.set_state(self.CHASE)
        return False

    def turn_to(self, point, dt, rate=6.0):
        delta = point - self.pos
        wanted = math.atan2(float(delta[0]), float(delta[2]))
        diff = angle_diff(wanted, self.yaw)
        self.yaw += max(-rate * dt, min(rate * dt, diff))
        return abs(diff)

    def walk_to(self, goal, speed, world, dt, face=True):
        # يتبع مسار A* ويعيد True عند الوصول
        flat = vec3(goal[0] - self.pos[0], 0, goal[2] - self.pos[2])
        if np.linalg.norm(flat) < 0.6:
            self.path = []
            return True
        self.path_timer -= dt
        if self.path_timer <= 0:
            self.path = world.find_path(self.pos, goal)
            self.path_timer = random.uniform(0.7, 1.2)
        while self.path and math.hypot(self.path[0][0] - self.pos[0], self.path[0][2] - self.pos[2]) < 0.5:
            self.path.pop(0)
        target = self.path[0] if self.path else goal
        step = normalize(vec3(target[0] - self.pos[0], 0, target[2] - self.pos[2]))
        self.velocity = step * speed
        if face:
            self.turn_to(self.pos + step, dt)
        return False

    def find_cover(self, player, world):
        near = sorted(world.cover_points,
                      key=lambda c: (c[0] - self.pos[0]) ** 2 + (c[1] - self.pos[2]) ** 2)[:10]
        threat = player.eye_position()
        for x, z in near:
            if math.hypot(x - self.pos[0], z - self.pos[2]) > 14:
                break
            if world.nav[world.to_cell((x, 0, z))]:
                continue
            if not world.line_of_sight(threat, vec3(x, 0.85, z)):
                return vec3(x, 0, z)
        return None

    def shoot(self, player):
        spec = self.weapon.spec
        if not self.weapon.fire():
            return
        eye = self.eye_position()
        chest = player.pos + vec3(0, 1.2 - 0.45 * player.crouch, 0)
        dist = float(np.linalg.norm(chest - eye))
        player_speed = math.hypot(player.velocity[0], player.velocity[2])
        error = 1.2 + (1.0 - self.accuracy) * 5.0 + player_speed * 0.45
        if player.crouching:
            error *= 1.35
        error *= 1.0 + max(0.0, dist - 12.0) / 45.0
        if spec.key == "sniper":
            error *= 0.45
        falloff = max(0.35, 1.0 - dist / (spec.max_range * 1.2))
        base = min(spec.damage, 55.0) * 0.36 * self.difficulty["damage"] * falloff
        pellets = 5 if spec.key == "shotgun" else 1
        for _ in range(pellets):
            jitter = vec3(random.gauss(0, 1), random.gauss(0, 1), random.gauss(0, 1))
            spread = error + (spec.spread if pellets > 1 else 0.0)
            direction = normalize(normalize(chest - eye) + jitter * math.radians(spread) * 0.6)
            self.events.append(("shot", Shot(eye.copy(), direction, self.muzzle_world.copy(),
                                             base, spec.max_range, False, spec.key)))
        self.kick(spec.recoil)
        self.events.append(("muzzle", self.muzzle_world.copy(), self.forward()))
        side = self.right() * random.uniform(1.4, 2.4) + vec3(0, 2.0, 0)
        self.events.append(("casing", self.eject_world.copy(), side))
        self.events.append(("sound", spec.key, self.pos.copy()))

    def update(self, dt, world, player):
        self.velocity = vec3()
        if self.dead:
            self.physics(dt, world)
            self.animate(dt)
            return
        self.state_time += dt
        self.sense_timer -= dt
        if self.sense_timer <= 0:
            self.sense_timer = 0.15
            self.visible = self.can_see(player, world)
        if self.visible:
            self.seen_time += dt
            self.lost_time = 0.0
            self.last_seen = player.pos.copy()
            self.set_state(self.COMBAT)
        else:
            self.lost_time += dt
            self.seen_time = max(0.0, self.seen_time - dt * 0.5)
        for sound in self.weapon.update(dt):
            self.events.append(("sound", sound, self.pos.copy()))
        getattr(self, "update_" + self.state)(dt, world, player)
        self.physics(dt, world)
        self.animate(dt)

    def update_guard(self, dt, world, player):
        self.aim = approach(self.aim, 0.0, 5, dt)
        self.aim_pitch = 0.0
        self.crouching = False
        if self.goal is None:
            self.yaw += math.sin(self.clock * 0.7) * 0.6 * dt
            if self.state_time > 3.5:
                spot = self.home + vec3(random.uniform(-5, 5), 0, random.uniform(-5, 5))
                if not world.nav[world.to_cell(spot)]:
                    self.goal = spot
                self.state_time = 0.0
        elif self.walk_to(self.goal, 1.3, world, dt) or self.state_time > 7:
            self.goal = None
            self.state_time = 0.0

    def update_alert(self, dt, world, player):
        self.aim = approach(self.aim, 0.6, 5, dt)
        self.turn_to(self.last_seen, dt, 3.0)
        if self.state_time > 2.0:
            self.set_state(self.CHASE)

    def update_chase(self, dt, world, player):
        self.aim = approach(self.aim, 0.3, 5, dt)
        self.aim_pitch = 0.0
        self.crouching = False
        arrived = self.walk_to(self.last_seen, 3.4, world, dt)
        if arrived or self.state_time > 12:
            self.yaw += 1.5 * dt
            if self.state_time > 15 or (arrived and self.state_time > 5):
                self.home = self.pos.copy()
                self.goal = None
                self.set_state(self.GUARD)

    def update_combat(self, dt, world, player):
        if player.dead:
            self.set_state(self.GUARD)
            return
        self.aim = approach(self.aim, 1.0, 9, dt)
        need_cover = self.weapon.reloading or self.health < self.max_health * 0.4
        if need_cover and self.cover is None and self.cover_time <= 0:
            self.cover = self.find_cover(player, world)
            self.cover_time = 4.0
        self.cover_time -= dt
        if self.cover_time <= 0:
            self.cover = None
        if self.cover is not None:
            arrived = self.walk_to(self.cover, 3.8, world, dt, face=False)
            self.crouching = arrived
        else:
            self.crouching = False
        if not self.visible:
            if self.lost_time > 1.5 and self.cover is None:
                self.set_state(self.CHASE)
            self.turn_to(self.last_seen, dt)
            return
        off = self.turn_to(player.pos, dt, 7.0)
        delta = player.pos - self.pos
        flat = math.hypot(delta[0], delta[2])
        self.aim_pitch = math.atan2(float(delta[1]) - 0.3, max(flat, 0.1))
        if self.cover is None:
            self.strafe_time -= dt
            if self.strafe_time <= 0:
                self.strafe_time = random.uniform(0.6, 1.6)
                self.strafe_dir = random.choice((-1.0, 0.0, 1.0))
            move = self.right() * self.strafe_dir * 1.7
            if self.weapon.spec.key == "shotgun" and flat > 10:
                move += self.forward() * 2.4
            self.velocity = move
        if self.weapon.ammo <= 0:
            if self.weapon.start_reload():
                self.events.append(("reload", self.pos.copy()))
            return
        # لا يطلق النار قبل انقضاء زمن رد الفعل
        if self.seen_time < self.reaction or off > 0.25 or self.weapon.reloading:
            return
        if self.pause > 0:
            self.pause -= dt
            return
        if self.burst <= 0:
            self.burst = random.randint(3, 6) if self.weapon.spec.auto else random.randint(1, 3)
        if self.weapon.cooldown <= 0:
            self.shoot(player)
            self.burst -= 1
            if self.burst <= 0:
                self.pause = random.uniform(0.6, 1.4) * max(0.6, self.difficulty["reaction"])


# ============================================================
# موديل الدبابة
# ============================================================
class TankModel:
    def __init__(self):
        paint = Material("tank", metal=0.45)
        numbered = Material("tank_number", metal=0.45)
        steel = Material("gun_metal", metal=0.8)
        black = Material("gun_plastic")
        hull = MeshBuilder()
        # جسم مدرع بصفائح مائلة
        profile = [(-2.55, .65), (-2.35, 1.35), (1.35, 1.35), (2.65, .85), (2.3, .42), (-2.3, .42)]
        for (z0, y0), (z1, y1) in zip(profile, profile[1:] + profile[:1]):
            hull.quad(paint, (-1.1, y0, z0), (1.1, y0, z0), (1.1, y1, z1), (-1.1, y1, z1))
        for x in (-1.1, 1.1):
            for i in range(1, len(profile) - 1):
                pts = [(x, profile[k][1], profile[k][0]) for k in (0, i, i + 1)]
                hull.add(paint, pts, [(x, 0, 0)] * 3, [(k[2] * .25, k[1] * .5) for k in pts])
        for side in (-1, 1):
            hull.box(paint, (side * 1.48, 1.08, 0), (.72, .07, 5.0))  # رفرف الجنزير
            hull.box(paint, (side * 1.45, 1.25, -1.5), (.55, .28, 1.0))  # صناديق تخزين
            hull.box(black, (side * 1.45, 1.4, -1.5), (.45, .03, .06))
            hull.superellipsoid(Material("glass_lit", emissive=0.4), (side * .75, 1.05, 2.3), (.13, .1, .08))
        for i in range(8):
            hull.box(black, (0, 1.37, -2.15 + i * .11), (1.3, .03, .055))
        for x in (-.7, .7):
            hull.tube(steel, (x, .95, -2.4), (x, .95, -2.75), .11)
        turret = MeshBuilder()
        turret.loft(paint, [(.72, .7, .85, 0, -.15), (.6, .95, 1.1, 0, -.1),
                            (.25, 1.12, 1.32, 0, 0), (-.08, .98, 1.15, 0, 0)], seg=20, squareness=.65)
        for x in (-1.085, 1.085):
            turret.quad(numbered, (x, .55, .5 if x > 0 else -.5), (x, .55, -.5 if x > 0 else .5),
                        (x, .1, -.5 if x > 0 else .5), (x, .1, .5 if x > 0 else -.5))
        turret.tube(paint, (-.42, .7, -.35), (-.42, .9, -.35), .34, seg=16)
        turret.box(paint, (0, .4, -1.45), (1.6, .42, .6))
        turret.tube(steel, (.75, .6, -.95), (.82, 2.4, -1.15), .018, .006, seg=6)
        barrel = MeshBuilder()
        barrel.superellipsoid(paint, (0, 0, .15), (.38, .3, .28), .35, .35)
        barrel.tube(paint, (0, 0, .2), (0, 0, 2.0), .15, .125, seg=16)
        barrel.tube(paint, (0, 0, 1.45), (0, 0, 1.95), .18, seg=16)
        barrel.tube(paint, (0, 0, 2.0), (0, 0, 3.1), .115, .1, seg=16)
        barrel.tube(steel, (0, 0, 3.05), (0, 0, 3.35), .16, seg=16)
        barrel.tube(black, (0, 0, 3.35), (0, 0, 3.36), .09, seg=12)
        gun = MeshBuilder()
        gun.tube(steel, (0, 0, 0), (0, .25, 0), .045)
        gun.superellipsoid(steel, (0, .32, .05), (.08, .08, .25), .25, .25)
        gun.tube(steel, (0, .33, .28), (0, .33, .95), .028)
        gun.box(paint, (.14, .3, .0), (.16, .18, .24))
        wheel = MeshBuilder()
        wheel.tube(black, (-.24, 0, 0), (.24, 0, 0), .41, seg=18)
        wheel.tube(paint, (-.26, 0, 0), (.26, 0, 0), .29, seg=18)
        wheel.tube(steel, (-.3, 0, 0), (.3, 0, 0), .09, seg=10)
        for i in range(6):
            a = i * TAU / 6
            y, z = math.cos(a) * .2, math.sin(a) * .2
            wheel.tube(steel, (-.28, y, z), (.28, y, z), .03, seg=6)
        self.hull, self.turret, self.barrel = hull.build(), turret.build(), barrel.build()
        self.gun, self.wheel = gun.build(), wheel.build()
        link = MeshBuilder()
        self.link_material = Material("tank", (0.45, 0.42, 0.4, 1.0), metal=0.6)
        link.box(self.link_material, (0, 0, 0), (.62, .075, .19))
        link.box(self.link_material, (0, .055, 0), (.56, .04, .06))
        link.box(self.link_material, (0, -.06, 0), (.09, .07, .09))
        self.link_vertices = np.vstack(link.groups[self.link_material])

    def release(self):
        for model in (self.hull, self.turret, self.barrel, self.gun, self.wheel):
            model.release()


# ============================================================
# الدبابة: الحركة والبرج والقذائف والتدمير
# ============================================================
class Tank:
    RADIUS = 1.9
    LINKS = 46

    def __init__(self, model, pos, info, difficulty):
        self.model = model
        self.pos = np.array(pos, np.float32)
        self.yaw = math.pi
        self.turret_yaw = math.pi
        self.pitch = 0.0
        self.difficulty = difficulty
        self.health = (900.0 + info.number * 6.0) * difficulty["health"]
        self.dead = False
        self.path = []
        self.path_timer = 0.0
        self.fire_timer = 4.0
        self.mg_timer = 3.0
        self.mg_burst = 0
        self.recoil = 0.0
        self.track = [0.0, 0.0]  # إزاحة الجنزير الأيمن والأيسر
        self.smoke_timer = 0.0
        self.dust_timer = 0.0
        self.events = []
        self.links = Mesh(model.link_vertices)
        self.update_tracks()

    def rotation(self, yaw):
        return mat_chain(mat_translate(*self.pos), mat_rot_y(yaw))

    def turret_matrix(self):
        return mat_chain(mat_translate(*self.pos), mat_translate(0, 1.45, 0), mat_rot_y(self.turret_yaw))

    def barrel_matrix(self):
        return mat_chain(self.turret_matrix(), mat_translate(0, .3, 1.15), mat_rot_x(-self.pitch),
                         mat_translate(0, 0, -.35 * self.recoil))

    @staticmethod
    def track_point(s):
        # موضع وزاوية حلقة على مسار الجنزير البيضاوي
        straight, r = 4.0, 0.46
        arc = math.pi * r
        s %= 2 * (straight + arc)
        if s < straight:
            return 0.5 + r, -2.0 + s, 0.0
        s -= straight
        if s < arc:
            a = s / r
            return 0.5 + r * math.cos(a), 2.0 + r * math.sin(a), a
        s -= arc
        if s < straight:
            return 0.5 - r, 2.0 - s, math.pi
        a = (s - straight) / r
        return 0.5 - r * math.cos(a), -2.0 - r * math.sin(a), math.pi + a

    def update_tracks(self):
        total = 2 * (4.0 + math.pi * 0.46)
        matrices = []
        for index, side in enumerate((1.0, -1.0)):
            for i in range(self.LINKS):
                y, z, a = self.track_point(i * total / self.LINKS + self.track[index])
                matrices.append(mat_chain(mat_translate(side * 1.48, y, z), mat_rot_x(a)))
        self.links.set_instances(matrices)

    def ray_hit(self, origin, direction, max_dist):
        # تقاطع مع صندوقي الجسم والبرج في الإحداثيات المحلية
        best = None
        for yaw, lo, hi in ((self.yaw, (-1.85, 0.0, -2.7), (1.85, 1.4, 2.7)),
                            (self.turret_yaw, (-1.15, 1.4, -1.6), (1.15, 2.3, 1.3))):
            inverse = mat_rot_y(-yaw)[:3, :3]
            o = inverse @ (origin - self.pos)
            d = inverse @ direction
            d = np.where(np.abs(d) < 1e-6, 1e-6, d)
            t0, t1 = (np.array(lo) - o) / d, (np.array(hi) - o) / d
            enter = float(np.minimum(t0, t1).max())
            leave = float(np.maximum(t0, t1).min())
            if 0 < enter <= leave and enter <= max_dist and (best is None or enter < best):
                best = enter
        return best

    def take_damage(self, amount, direction, weapon="explosion"):
        if self.dead:
            return False
        factor = {"pistol": 0.15, "smg": 0.15, "rifle": 0.25, "shotgun": 0.15,
                  "sniper": 0.7}.get(weapon, 1.0)
        # نقطة الضعف: الرصاص القادم من الخلف
        if float(np.dot(direction, forward_from(self.yaw))) > 0.55:
            factor *= 3.0
        self.health -= amount * factor
        if self.health > 0:
            return False
        self.dead = True
        self.pitch = -0.12
        self.events.append(("explosion", self.pos + vec3(0, 1.4, 0), 2.2))
        self.events.append(("sound", "tank_explosion", self.pos.copy()))
        return True

    def push_out(self, position, radius):
        # منع اللاعب والأعداء من المرور خلال الدبابة
        dx, dz = position[0] - self.pos[0], position[2] - self.pos[2]
        dist = math.hypot(dx, dz)
        reach = self.RADIUS + radius
        if 1e-4 < dist < reach and position[1] < 2.0:
            position[0] += dx / dist * (reach - dist)
            position[2] += dz / dist * (reach - dist)

    def update(self, dt, world, player):
        if self.dead:
            self.smoke_timer -= dt
            if self.smoke_timer <= 0:
                self.smoke_timer = 0.09
                self.events.append(("smoke", self.pos + vec3(random.uniform(-.5, .5), 2.0,
                                                             random.uniform(-.8, .8))))
            return
        delta = player.pos - self.pos
        dist = math.hypot(delta[0], delta[2])
        eye = self.pos + vec3(0, 2.4, 0)
        visible = not player.dead and dist < 60 and world.line_of_sight(eye, player.eye_position())
        speed, turn = 0.0, 0.0
        if not player.dead and (dist > 17 or not visible):
            self.path_timer -= dt
            if self.path_timer <= 0:
                self.path = world.find_path(self.pos, player.pos, wide=True)
                self.path_timer = 2.0
            while self.path and math.hypot(self.path[0][0] - self.pos[0], self.path[0][2] - self.pos[2]) < 1.2:
                self.path.pop(0)
            if self.path:
                target = self.path[0]
                wanted = math.atan2(float(target[0] - self.pos[0]), float(target[2] - self.pos[2]))
                diff = angle_diff(wanted, self.yaw)
                turn = max(-0.7, min(0.7, diff * 2.0))
                if abs(diff) < 0.6:
                    speed = 1.7
        self.yaw += turn * dt
        before = self.pos.copy()
        self.pos += forward_from(self.yaw) * speed * dt
        world.resolve_circle(self.pos, self.RADIUS)
        moved = float(np.linalg.norm(self.pos - before)) / max(dt, 1e-4)
        for index, side in enumerate((1.0, -1.0)):
            self.track[index] += (moved - side * turn * 1.48) * dt
        if moved > 0.1 or abs(turn) > 0.1:
            self.update_tracks()
            self.dust_timer -= dt
            if self.dust_timer <= 0:
                self.dust_timer = 0.12
                back = self.pos - forward_from(self.yaw) * 2.5
                self.events.append(("dust", back.copy()))
        self.recoil = approach(self.recoil, 0.0, 5, dt)
        aim_yaw = math.atan2(float(delta[0]), float(delta[2])) if visible else self.yaw
        diff = angle_diff(aim_yaw, self.turret_yaw)
        self.turret_yaw += max(-0.75 * dt, min(0.75 * dt, diff))
        wanted_pitch = math.atan2(float(player.pos[1]) + 0.8 - 1.75, max(dist, 3.0)) if visible else 0.0
        self.pitch = approach(self.pitch, max(-0.14, min(0.35, wanted_pitch)), 3, dt)
        self.fire_timer -= dt
        if visible and abs(diff) < 0.06 and self.fire_timer <= 0 and dist > 5:
            self.fire_cannon(player)
        self.update_machine_gun(dt, player, visible, dist, diff)

    def fire_cannon(self, player):
        self.fire_timer = random.uniform(4.5, 6.5) * max(0.8, self.difficulty["reaction"])
        self.recoil = 1.0
        barrel = self.barrel_matrix()
        muzzle = transform_point(barrel, vec3(0, 0, 3.45))
        scatter = vec3(random.gauss(0, .6), random.gauss(0, .2), random.gauss(0, .6))
        scatter *= 1.4 / self.difficulty["accuracy"]
        direction = normalize(player.pos + vec3(0, .6, 0) + scatter - muzzle)
        self.events.append(("shell", muzzle, direction))
        self.events.append(("muzzle", muzzle, direction))
        self.events.append(("sound", "cannon", self.pos.copy()))

    def update_machine_gun(self, dt, player, visible, dist, diff):
        self.mg_timer -= dt
        if not (visible and abs(diff) < 0.2 and dist < 35) or self.mg_timer > 0:
            return
        if self.mg_burst <= 0:
            self.mg_burst = 5
        muzzle = transform_point(self.turret_matrix(), vec3(-.42, 1.23, .6))
        aim = normalize(player.pos + vec3(0, 1.0, 0) - muzzle)
        jitter = vec3(random.gauss(0, 1), random.gauss(0, 1), random.gauss(0, 1)) * 0.045
        self.events.append(("shot", Shot(muzzle, normalize(aim + jitter), muzzle,
                                         4.0 * self.difficulty["damage"], 60.0, False, "smg")))
        self.events.append(("muzzle", muzzle, aim))
        self.events.append(("sound", "smg", self.pos.copy()))
        self.mg_burst -= 1
        self.mg_timer = 0.11 if self.mg_burst > 0 else random.uniform(2.0, 3.5)

    def draw(self, renderer):
        tint = (0.2, 0.17, 0.15, 1.0) if self.dead else None
        hull = self.rotation(self.yaw)
        renderer.draw_model(self.model.hull, hull, tint)
        renderer.draw(self.links, self.model.link_material, hull, tint)
        for index, side in enumerate((1.0, -1.0)):
            for i in range(5):
                spin = mat_chain(hull, mat_translate(side * 1.48, .5, -1.9 + i * .95),
                                 mat_rot_x(self.track[index] / 0.41))
                renderer.draw_model(self.model.wheel, spin, tint)
        turret = self.turret_matrix()
        renderer.draw_model(self.model.turret, turret, tint)
        renderer.draw_model(self.model.barrel, self.barrel_matrix(), tint)
        renderer.draw_model(self.model.gun, mat_chain(turret, mat_translate(-.42, .9, -.35)), tint)

    def release(self):
        self.links.release()

# ============================================================
# شيدر خطوط الرصاص
# ============================================================
LINE_VS = """
#version 330 core
layout(location=0) in vec3 aPos;
layout(location=1) in vec4 aColor;
uniform mat4 uViewProj;
out vec4 vColor;
void main() {
    gl_Position = uViewProj * vec4(aPos, 1.0);
    vColor = aColor;
}
"""

LINE_FS = """
#version 330 core
in vec4 vColor;
out vec4 FragColor;
void main() {
    FragColor = vColor;
}
"""


class DynamicBuffer:
    # مخزن رؤوس يتغير كل إطار
    def __init__(self, layout):
        self.stride = sum(layout)
        self.vao = glGenVertexArrays(1)
        self.vbo = glGenBuffers(1)
        glBindVertexArray(self.vao)
        glBindBuffer(GL_ARRAY_BUFFER, self.vbo)
        offset = 0
        for location, size in enumerate(layout):
            glEnableVertexAttribArray(location)
            glVertexAttribPointer(location, size, GL_FLOAT, GL_FALSE, self.stride * 4,
                                  ctypes.c_void_p(offset * 4))
            offset += size
        glBindVertexArray(0)

    def draw(self, rows, mode):
        if not rows:
            return
        data = np.array(rows, np.float32).reshape(-1, self.stride)
        glBindVertexArray(self.vao)
        glBindBuffer(GL_ARRAY_BUFFER, self.vbo)
        glBufferData(GL_ARRAY_BUFFER, data.nbytes, data, GL_STREAM_DRAW)
        glDrawArrays(mode, 0, len(data))
        glBindVertexArray(0)


@dataclass
class Particle:
    pos: np.ndarray
    vel: np.ndarray
    color: tuple
    size: float
    life: float
    gravity: float = 0.0
    drag: float = 0.0
    grow: float = 0.0
    glow: bool = False
    age: float = 0.0


def random_vec(scale):
    return vec3(random.uniform(-scale, scale), random.uniform(-scale, scale), random.uniform(-scale, scale))


def align_to_normal(pos, normal, scale):
    helper = vec3(1, 0, 0) if abs(normal[0]) < 0.9 else vec3(0, 0, 1)
    x = normalize(helper - normal * float(np.dot(helper, normal)))
    z = np.cross(x, normal)
    m = mat_identity()
    m[:3, 0], m[:3, 1], m[:3, 2] = x * scale, normal, z * scale
    m[:3, 3] = pos + normal * 0.012
    return m


# ============================================================
# المؤثرات: جزيئات وظروف وثقوب وأضواء وخطوط رصاص
# ============================================================
class Effects:
    MAX_PARTICLES = 1400

    def __init__(self, sounds):
        self.sounds = sounds
        self.particles = []
        self.casings = []
        self.decals = []
        self.tracers = []
        self.lights = []
        disk = []
        for i in range(12):
            a, b = i * TAU / 12, (i + 1) * TAU / 12
            ra, rb = 1.0 + 0.25 * math.sin(i * 5.1), 1.0 + 0.25 * math.sin((i + 1) % 12 * 5.1)
            for x, z in ((0, 0), (math.cos(b) * rb, math.sin(b) * rb), (math.cos(a) * ra, math.sin(a) * ra)):
                disk.append([x, 0, z, 0, 1, 0, x * .5 + .5, z * .5 + .5])
        self.disk = Mesh(np.array(disk, np.float32))
        casing = MeshBuilder()
        brass = Material("gun_metal", (4.0, 2.9, 1.0, 1.0), metal=0.9, emissive=0.08)
        casing.tube(brass, (0, 0, -.028), (0, 0, .028), .011, seg=8)
        chip = MeshBuilder()
        chip.box(Material("wood"), (0, 0, 0), (.035, .015, .09))
        self.casing_model, self.chip_model = casing.build(), chip.build()
        self.hole_material = Material("gun_plastic", (0.25, 0.22, 0.2, 0.95), bump=0.0)
        self.scorch_material = Material("gun_plastic", (0.45, 0.4, 0.35, 0.75))
        self.point_buffer = DynamicBuffer((3, 4, 1))
        self.line_buffer = DynamicBuffer((3, 4))

    def add(self, pos, vel, color, size, life, **extra):
        if len(self.particles) < self.MAX_PARTICLES:
            self.particles.append(Particle(np.array(pos, np.float32), vel, color, size, life, **extra))

    def light(self, pos, color, ttl):
        self.lights.append([pos.copy(), color, ttl])

    def muzzle(self, pos, direction):
        for i in range(5):
            self.add(pos + direction * (i * .045), direction * 1.5 + random_vec(.4),
                     (1.0, random.uniform(.55, .85), .2, .95), .24 - i * .03, .05, glow=True)
        for _ in range(3):
            self.add(pos + direction * .1, direction * .7 + random_vec(.25) + vec3(0, .35, 0),
                     (.55, .55, .55, .22), .13, .9, drag=1.5, grow=.35)
        self.light(pos, (5.0, 2.8, 0.9), 0.06)

    def casing(self, pos, velocity):
        if len(self.casings) >= 80:
            self.casings.pop(0)
        self.casings.append({"pos": pos.copy(), "vel": velocity, "angle": random.uniform(0, TAU),
                             "spin": random.uniform(12, 24), "life": 6.0, "landed": False, "chip": False})

    def chips(self, pos, normal):
        for _ in range(5):
            self.casings.append({"pos": pos + normal * .05, "vel": normal * 2.0 + random_vec(1.6),
                                 "angle": random.uniform(0, TAU), "spin": random.uniform(5, 18),
                                 "life": 2.5, "landed": True, "chip": True})

    def dust(self, pos, count=4, color=(.62, .52, .38, .3)):
        for _ in range(count):
            self.add(pos + vec3(random.uniform(-.2, .2), .08, random.uniform(-.2, .2)),
                     vec3(random.uniform(-.5, .5), random.uniform(.2, .8), random.uniform(-.5, .5)),
                     color, .22, random.uniform(.5, 1.0), drag=1.8, grow=.5)

    def impact(self, pos, normal, surface):
        # شكل الإصابة يعتمد على نوع السطح
        if surface == "metal":
            for _ in range(10):
                self.add(pos, normal * random.uniform(2, 5) + random_vec(3.0), (1.0, .8, .35, 1.0),
                         .045, random.uniform(.15, .4), gravity=9.0, glow=True)
            self.light(pos, (2.0, 1.4, 0.5), 0.05)
        elif surface == "wood" or surface == "bark":
            self.chips(pos, normal)
            self.dust(pos, 2, (.55, .4, .24, .45))
        else:
            color = (.64, .62, .58, .55) if surface == "concrete" else (.58, .45, .3, .6)
            for _ in range(7):
                self.add(pos + normal * .05, normal * random.uniform(.5, 2.0) + random_vec(.8), color,
                         random.uniform(.05, .17), random.uniform(.3, .8), gravity=2.5, drag=2.0, grow=.25)
        if surface != "dirt" or normal[1] > 0.5:
            if len(self.decals) >= 120:
                self.decals.pop(0)
            self.decals.append([align_to_normal(pos, normal, .045), self.hole_material, 18.0])

    def blood_puff(self, pos, direction):
        for _ in range(6):
            self.add(pos, direction * 1.2 + random_vec(.7), (.38, .04, .03, .7), .07, .35,
                     gravity=5.0, grow=.1)

    def smoke(self, pos):
        self.add(pos, vec3(random.uniform(-.3, .5), random.uniform(1.0, 2.0), random.uniform(-.3, .3)),
                 (.07, .065, .06, .65), random.uniform(.5, .9), 3.5, drag=.25, grow=.7)

    def explosion(self, pos, scale=1.0):
        for _ in range(45):
            self.add(pos + random_vec(.4 * scale), random_vec(4.5 * scale) + vec3(0, 2, 0),
                     (1.0, random.uniform(.25, .75), .08, .95), random.uniform(.4, 1.1) * scale,
                     random.uniform(.2, .6), drag=3.0, grow=1.6, glow=True)
        for _ in range(30):
            self.smoke(pos + random_vec(1.0 * scale))
        for _ in range(50):
            self.add(pos, vec3(random.uniform(-6, 6), random.uniform(2, 11), random.uniform(-6, 6)),
                     (.3, .22, .14, 1.0), random.uniform(.06, .18), random.uniform(.8, 1.8), gravity=14.0)
        ground = vec3(pos[0], 0.004, pos[2])
        self.decals.append([align_to_normal(ground, vec3(0, 1, 0), 2.2 * scale), self.scorch_material, 60.0])
        self.light(pos + vec3(0, 1, 0), (40.0, 20.0, 6.0), 0.25)

    def tracer(self, start, end):
        delta = end - start
        length = float(np.linalg.norm(delta))
        if length > 0.5:
            self.tracers.append([start.copy(), delta / length, length, 0.0])

    def update(self, dt, cam_pos):
        alive = []
        for p in self.particles:
            p.age += dt
            if p.age >= p.life:
                continue
            p.vel = p.vel * max(0.0, 1.0 - p.drag * dt)
            p.vel[1] -= p.gravity * dt
            p.pos += p.vel * dt
            p.size += p.grow * dt
            if p.pos[1] < 0.02:
                p.pos[1], p.vel[1] = 0.02, 0.0
            alive.append(p)
        self.particles = alive
        for c in self.casings:
            c["life"] -= dt
            if c["vel"] is None:
                continue
            c["vel"][1] -= GRAVITY * dt
            c["pos"] += c["vel"] * dt
            c["angle"] += c["spin"] * dt
            if c["pos"][1] <= 0.015:
                c["pos"][1] = 0.015
                if not c["landed"]:
                    c["landed"] = True
                    self.sounds.play("casing", float(np.linalg.norm(c["pos"] - cam_pos)), 0.35)
                if abs(c["vel"][1]) < 1.2:
                    c["vel"] = None
                else:
                    c["vel"] = vec3(c["vel"][0] * .5, -c["vel"][1] * .3, c["vel"][2] * .5)
        self.casings = [c for c in self.casings if c["life"] > 0]
        for d in self.decals:
            d[2] -= dt
        self.decals = [d for d in self.decals if d[2] > 0]
        for light in self.lights:
            light[2] -= dt
        self.lights = [l for l in self.lights if l[2] > 0]
        for t in self.tracers:
            t[3] += 260.0 * dt
        self.tracers = [t for t in self.tracers if t[3] - 6.0 < t[2]]

    def apply_lights(self, program, cam_pos):
        near = sorted(self.lights, key=lambda l: float(np.linalg.norm(l[0] - cam_pos)))[:4]
        program.int("uLightCount", len(near))
        for i, (pos, color, _) in enumerate(near):
            program.vec3("uLightPos[%d]" % i, pos)
            program.vec3("uLightColor[%d]" % i, color)

    def draw_solid(self, renderer):
        for c in self.casings:
            model = self.chip_model if c["chip"] else self.casing_model
            renderer.draw_model(model, mat_chain(mat_translate(*c["pos"]), mat_rot_y(c["angle"]),
                                                 mat_rot_x(c["angle"] if c["vel"] is not None else 0.0)))
        glDepthMask(GL_FALSE)
        for matrix, material, ttl in self.decals:
            renderer.draw(self.disk, material, matrix, (1.0, 1.0, 1.0, min(1.0, ttl / 3.0)))
        glDepthMask(GL_TRUE)

    def draw_transparent(self, point_program, line_program, view_proj, point_scale, cam_pos):
        glEnable(GL_BLEND)
        glEnable(GL_PROGRAM_POINT_SIZE)
        glDepthMask(GL_FALSE)
        point_program.use()
        point_program.mat4("uViewProj", view_proj)
        point_program.float("uPointScale", point_scale)
        ordered = sorted(self.particles, key=lambda p: -float(np.sum((p.pos - cam_pos) ** 2)))
        for glow in (False, True):
            rows = []
            for p in ordered:
                if p.glow == glow:
                    fade = 1.0 - (p.age / p.life) ** 2
                    rows.append((*p.pos, p.color[0], p.color[1], p.color[2], p.color[3] * fade, p.size))
            glBlendFunc(GL_SRC_ALPHA, GL_ONE if glow else GL_ONE_MINUS_SRC_ALPHA)
            self.point_buffer.draw(rows, GL_POINTS)
        line_program.use()
        line_program.mat4("uViewProj", view_proj)
        rows = []
        for start, direction, length, head in self.tracers:
            a = start + direction * max(0.0, min(length, head - 6.0))
            b = start + direction * min(length, head)
            rows.append((*a, 1.0, .65, .2, .05))
            rows.append((*b, 1.0, .95, .7, .95))
        glBlendFunc(GL_SRC_ALPHA, GL_ONE)
        self.line_buffer.draw(rows, GL_LINES)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glDepthMask(GL_TRUE)


# ============================================================
# الأصول المشتركة: الموديلات تبنى مرة واحدة
# ============================================================
class Assets:
    def __init__(self, textures, sounds):
        self.textures = textures
        self.sounds = sounds
        self.weapon_models = {key: WeaponModel(key) for key in WEAPONS}
        self.player_models = {key: HumanModel(c.outfit) for key, c in CHARACTERS.items()}
        self.enemy_models = build_enemy_models()
        self.tank_model = TankModel()
        shell = MeshBuilder()
        shell.superellipsoid(Material("gun_metal", metal=0.8, emissive=0.5), (0, 0, 0), (.09, .09, .28))
        self.shell_model = shell.build()


# ============================================================
# جلسة المرحلة: تربط العالم واللاعب والأعداء والرصاص
# ============================================================
class GameSession:
    def __init__(self, number, assets, save):
        settings = save.data["settings"]
        difficulty = DIFFICULTY[settings["difficulty"]]
        self.number = number
        self.assets = assets
        self.save = save
        self.sounds = assets.sounds
        self.world = World(number, QUALITY_PRESETS[settings["quality"]])
        key = save.data["character"]
        self.player = Player(assets.player_models[key], self.world.player_start, key, save.data["loadout"])
        rng = random.Random(500 + number)
        self.enemies = [Enemy(rng.choice(assets.enemy_models), p, self.world.info, difficulty, rng)
                        for p in self.world.enemy_spawns]
        self.tanks = [Tank(assets.tank_model, p, self.world.info, difficulty) for p in self.world.tank_spawns]
        self.camera = Camera(0.0)
        self.effects = Effects(self.sounds)
        self.shells = []
        self.state = "playing"
        self.timer = 0.0
        self.kills = 0
        self.coins_earned = 0
        self.hit_marker = 0.0
        self.message = ""
        self.message_time = 0.0
        self.cleared = False
        self.player.pose(assets.weapon_models)
        self.camera.update(0.016, self.player, self.world)

    def show(self, key, duration=2.5):
        self.message, self.message_time = key, duration

    def enemies_left(self):
        return sum(not e.dead for e in self.enemies) + sum(not t.dead for t in self.tanks)

    def distance(self, pos):
        return float(np.linalg.norm(pos - self.camera.eye))

    def reward_kill(self, coins):
        self.kills += 1
        self.coins_earned += coins
        self.sounds.play("coin", volume=0.6)

    def update(self, dt, inp):
        settings = self.save.data["settings"]
        player = self.player
        self.hit_marker = max(0.0, self.hit_marker - dt)
        self.message_time = max(0.0, self.message_time - dt)
        targets = [e.pos + vec3(0, 1.3 - .5 * e.crouch, 0) for e in self.enemies
                   if not e.dead and self.world.line_of_sight(self.camera.eye, e.pos + vec3(0, 1.3, 0))] \
            if settings["aim_assist"] else []
        player.pose(self.assets.weapon_models)
        player.update(dt, inp, self.camera, self.world, self.sounds, settings, targets)
        for enemy in self.enemies:
            if enemy.state == Enemy.COMBAT and not enemy.dead:
                enemy.pose(self.assets.weapon_models)
            enemy.update(dt, self.world, player)
        for tank in self.tanks:
            tank.update(dt, self.world, player)
        self.separate_bodies()
        self.process_player_events()
        for actor in self.enemies + self.tanks:
            self.process_actor_events(actor)
        self.update_shells(dt)
        self.effects.update(dt, self.camera.eye)
        self.update_mission(dt)

    def separate_bodies(self):
        bodies = [self.player] + [e for e in self.enemies if not e.dead]
        for i, a in enumerate(bodies):
            for b in bodies[i + 1:]:
                dx, dz = b.pos[0] - a.pos[0], b.pos[2] - a.pos[2]
                dist = math.hypot(dx, dz)
                if 1e-4 < dist < 0.7 and abs(b.pos[1] - a.pos[1]) < 1.0:
                    push = (0.7 - dist) / dist * 0.5
                    a.pos[0] -= dx * push
                    a.pos[2] -= dz * push
                    b.pos[0] += dx * push
                    b.pos[2] += dz * push
            for tank in self.tanks:
                tank.push_out(a.pos, a.RADIUS)
            self.world.resolve_circle(a.pos, a.RADIUS, float(a.pos[1]))

    def process_player_events(self):
        player = self.player
        index = 0
        while index < len(player.events):  # صوت الخطوة قد يضيف حدث غبار
            event = player.events[index]
            index += 1
            kind = event[0]
            if kind == "shot":
                self.fire_bullet(event[1])
            elif kind == "casing":
                self.effects.casing(event[1], event[2])
            elif kind == "muzzle":
                self.effects.muzzle(event[1], event[2])
                for enemy in self.enemies:
                    enemy.hear(player.pos)
            elif kind == "step":
                player.footstep_sound(self.world, self.sounds)
            elif kind == "land":
                self.sounds.play("land")
                self.effects.dust(event[1], 6)
            elif kind == "dust":
                self.effects.dust(event[1], 3)
            elif kind == "reload":
                self.show("reloading", player.weapon.spec.reload_time)
        player.events.clear()

    def process_actor_events(self, actor):
        for event in actor.events:
            kind = event[0]
            if kind == "shot":
                self.fire_bullet(event[1])
            elif kind == "shell":
                self.shells.append([event[1].copy(), event[2] * 45.0, 4.0])
            elif kind == "muzzle":
                self.effects.muzzle(event[1], event[2])
            elif kind == "casing":
                if self.distance(event[1]) < 25:
                    self.effects.casing(event[1], event[2])
            elif kind == "sound":
                self.sounds.play(event[1], self.distance(event[2]))
            elif kind == "step":
                pos = event[1]
                paved = abs(pos[0] - self.world.road_x) < 6 or abs(pos[2] - self.world.road_z) < 6
                self.sounds.play("step_asphalt" if paved else "step_dirt", self.distance(pos) * 1.6, 0.4)
                if not paved and actor.run > 0.5:
                    self.effects.dust(pos, 2)
            elif kind == "dust":
                self.effects.dust(event[1], 5)
            elif kind == "smoke":
                self.effects.smoke(event[1])
            elif kind == "explosion":
                self.explode(event[1], event[2], damaging=False)
        actor.events.clear()

    # ---------- الرصاص: يتوقف عند أول سطح يصيبه ----------
    def fire_bullet(self, shot):
        dist, surface, normal = self.world.raycast(shot.origin, shot.direction, shot.max_range)
        target, mult = None, 1.0
        for tank in self.tanks:
            t = tank.ray_hit(shot.origin, shot.direction, dist)
            if t is not None and t < dist:
                dist, target, surface, normal = t, tank, "metal", -shot.direction
        bodies = self.enemies if shot.from_player else [self.player]
        for body in bodies:
            found = ray_body(body, shot.origin, shot.direction, dist)
            if found is not None:
                dist, mult, target = found[0], found[1], body
        point = shot.origin + shot.direction * dist
        self.effects.tracer(shot.muzzle, point)
        if isinstance(target, Tank):
            self.effects.impact(point, normal, "metal")
            if shot.from_player:
                self.hit_marker = 0.15
                if target.take_damage(shot.damage, shot.direction, shot.weapon):
                    self.reward_kill(120 + self.number * 3)
        elif isinstance(target, Enemy):
            self.hit_marker = 0.15
            self.effects.blood_puff(point, shot.direction)
            if target.take_damage(shot.damage * mult, shot.direction):
                self.reward_kill(15 + self.number)
        elif target is self.player:
            self.player.take_damage(shot.damage, shot.direction, self.sounds, self.camera)
        else:
            if surface is not None:
                self.effects.impact(point, normal, surface)
            if not shot.from_player:
                head = self.player.eye_position()
                along = float(np.dot(head - shot.origin, shot.direction))
                if 0 < along < dist:
                    miss = float(np.linalg.norm(shot.origin + shot.direction * along - head))
                    if miss < 1.6:
                        self.sounds.play("whiz", volume=1.0 - miss * 0.4)

    # ---------- قذائف الدبابة والانفجارات ----------
    def update_shells(self, dt):
        remaining = []
        for shell in self.shells:
            pos, velocity, life = shell
            velocity[1] -= 3.0 * dt
            step = velocity * dt
            length = float(np.linalg.norm(step))
            direction = step / max(length, 1e-6)
            dist, surface, _ = self.world.raycast(pos, direction, length)
            body = ray_body(self.player, pos, direction, dist)
            if body is not None:
                dist, surface = body[0], "body"
            shell[2] = life - dt
            if surface is not None or shell[2] <= 0:
                self.explode(pos + direction * max(0.0, dist - 0.2), 1.0, damaging=True)
                continue
            shell[0] = pos + step
            self.effects.add(pos.copy(), vec3(), (.6, .6, .6, .3), .18, .4, grow=.6)
            remaining.append(shell)
        self.shells = remaining

    def explode(self, pos, scale, damaging):
        self.effects.explosion(pos, scale)
        self.camera.add_shake(max(0.0, 1.0 - self.distance(pos) / 30.0))
        if not damaging:
            return
        self.sounds.play("explosion", self.distance(pos) * 0.5)
        radius = 7.0
        for body in [self.player] + self.enemies:
            if body.dead:
                continue
            chest = body.pos + vec3(0, 1.0, 0)
            delta = chest - pos
            dist = float(np.linalg.norm(delta))
            if dist >= radius or not self.world.line_of_sight(pos + vec3(0, .4, 0), chest):
                continue
            damage = 75.0 * (1.0 - dist / radius)
            if body is self.player:
                damage *= DIFFICULTY[self.save.data["settings"]["difficulty"]]["damage"]
                body.take_damage(damage, normalize(delta), self.sounds, self.camera)
            elif body.take_damage(damage * 1.5, normalize(delta)):
                self.kills += 1

    # ---------- هدف المرحلة: الأعداء ثم العلم ----------
    def update_mission(self, dt):
        player = self.player
        if self.state == "playing":
            if player.dead:
                self.state, self.timer = "dying", 0.0
                return
            if not self.cleared and self.enemies_left() == 0:
                self.cleared = True
                self.show("all_dead", 4.0)
            flag = self.world.flag_pos
            if self.cleared and math.hypot(player.pos[0] - flag[0], player.pos[2] - flag[2]) < 2.2:
                self.state, self.timer = "celebrate", 0.0
                player.celebrating = True
                player.crouching = False
                self.camera.orbit = self.camera.yaw + math.pi
                self.show("flag_taken", 4.0)
                self.sounds.play("win")
        elif self.state == "dying":
            self.timer += dt
            if self.timer > 3.0:
                self.finish(False)
        elif self.state == "celebrate":
            self.timer += dt
            if self.timer > 6.0:
                self.finish(True)

    def finish(self, won):
        data = self.save.data
        if won:
            self.coins_earned += self.world.info.reward
            data["unlocked"] = max(data["unlocked"], min(TOTAL_LEVELS, self.number + 1))
        data["coins"] += self.coins_earned
        self.save.save()
        self.state = "won" if won else "lost"

    # ---------- الرسم ----------
    def draw_solid(self, renderer, frustum, cam_pos, shadow_pass=False):
        self.world.draw(renderer, frustum, cam_pos, shadow_pass)
        models = self.assets.weapon_models
        self.player.draw(renderer, models)
        limit = self.world.preset["view_dist"]
        for enemy in self.enemies:
            if (np.linalg.norm(enemy.pos - cam_pos) < limit
                    and frustum.sphere_visible(enemy.pos + vec3(0, 1, 0), 2.0)):
                enemy.draw(renderer, models)
        for tank in self.tanks:
            if frustum.sphere_visible(tank.pos + vec3(0, 1, 0), 5.0):
                tank.draw(renderer)
        for pos, velocity, _ in self.shells:
            yaw = math.atan2(float(velocity[0]), float(velocity[2]))
            renderer.draw_model(self.assets.shell_model, mat_chain(mat_translate(*pos), mat_rot_y(yaw)))
        if not shadow_pass:
            self.effects.draw_solid(renderer)

    def release(self):
        self.world.release()
        for tank in self.tanks:
            tank.release()
            
# ============================================================
# 10) واجهة اللعب (HUD) والقوائم والمتاجر والإعدادات
# ============================================================
UI_WHITE = (1.0, 1.0, 1.0, 1.0)
UI_GREY = (0.62, 0.66, 0.70, 1.0)
UI_GOLD = (1.0, 0.76, 0.22, 1.0)
UI_RED = (0.92, 0.22, 0.18, 1.0)
UI_GREEN = (0.32, 0.82, 0.36, 1.0)
UI_PANEL = (0.05, 0.07, 0.09, 0.78)
UI_BUTTON = (0.13, 0.17, 0.21, 0.92)


class UserInterface:
    MAX_TEXTURES = 300
    LEVELS_PER_PAGE = 20

    def __init__(self, program, localizer, sounds, save):
        self.program = program
        self.loc = localizer
        self.sounds = sounds
        self.save = save
        self.buffer = DynamicBuffer((2, 2, 4))  # موضع + إحداثي خامة + لون
        self.rows = []
        self.textures = {}  # (النص، الحجم) -> (الخامة، العرض، الارتفاع)
        self.inp = None
        self.culling = False
        # التنقل بلوحة المفاتيح
        self.screen_name = ""
        self.focus = 0
        self.index = 0
        self.count = 0
        self.columns = 1
        self.keyboard = False
        self.last_mouse = (0, 0)
        # حالة القوائم
        self.level = save.data["unlocked"]
        self.page = (self.level - 1) // self.LEVELS_PER_PAGE
        self.toast_key = ""
        self.toast_until = 0.0
        # حالة واجهة اللعب
        self.hud_session = None
        self.hint_time = 0.0

    # ---------- بداية ونهاية الإطار ----------
    def begin(self, inp=None):
        self.inp = inp
        self.index = 0
        self.rows = []
        self.culling = bool(glIsEnabled(GL_CULL_FACE))
        glViewport(0, 0, SCREEN_W, SCREEN_H)
        glDisable(GL_DEPTH_TEST)
        glDisable(GL_CULL_FACE)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        self.program.use()
        self.program.vec2("uScreen", SCREEN_W, SCREEN_H)
        self.program.int("uTex", 0)
        if inp is not None:
            if inp.mouse_pos != self.last_mouse:
                self.keyboard = False
                self.last_mouse = inp.mouse_pos

    def end(self):
        self.flush()
        self.count = self.index
        glDisable(GL_BLEND)
        glEnable(GL_DEPTH_TEST)
        if self.culling:
            glEnable(GL_CULL_FACE)

    def screen(self, name, columns=1):
        # تصفير التركيز عند تغيير الشاشة ثم قراءة الأسهم
        if name != self.screen_name:
            self.screen_name, self.focus, self.count = name, 0, 0
            self.toast_key = ""
        self.columns = columns
        if self.inp is None or self.count == 0:
            return
        step = 0
        if self.inp.tapped(pygame.KSCAN_LEFT):
            step = -1
        elif self.inp.tapped(pygame.KSCAN_RIGHT):
            step = 1
        elif self.inp.tapped(pygame.KSCAN_UP):
            step = -self.columns
        elif self.inp.tapped(pygame.KSCAN_DOWN):
            step = self.columns
        if step:
            if self.keyboard:
                self.focus = (self.focus + step) % self.count
            self.keyboard = True

    def escape(self):
        return self.inp.tapped(pygame.KSCAN_ESCAPE)

    # ---------- الأشكال ----------
    def quad(self, points, colors):
        for i in (0, 1, 2, 0, 2, 3):
            self.rows.append((points[i][0], points[i][1], 0.0, 0.0, *colors[i]))

    def triangle(self, a, b, c, color):
        for p in (a, b, c):
            self.rows.append((p[0], p[1], 0.0, 0.0, *color))

    def rect(self, x, y, w, h, color):
        self.quad(((x, y), (x + w, y), (x + w, y + h), (x, y + h)), (color,) * 4)

    def frame(self, x, y, w, h, color, thick=2):
        self.rect(x, y, w, thick, color)
        self.rect(x, y + h - thick, w, thick, color)
        self.rect(x, y + thick, thick, h - thick * 2, color)
        self.rect(x + w - thick, y + thick, thick, h - thick * 2, color)

    def round_rect(self, x, y, w, h, color, radius=8, steps=4):
        r = min(radius, w / 2, h / 2)
        corners = ((x + w - r, y + r, -math.pi / 2), (x + w - r, y + h - r, 0.0),
                   (x + r, y + h - r, math.pi / 2), (x + r, y + r, math.pi))
        points = []
        for cx, cy, start in corners:
            for i in range(steps + 1):
                a = start + i * (math.pi / 2) / steps
                points.append((cx + math.cos(a) * r, cy + math.sin(a) * r))
        center = (x + w / 2, y + h / 2)
        for a, b in zip(points, points[1:] + points[:1]):
            self.triangle(center, a, b, color)

    def line(self, a, b, color, thick=2.0):
        dx, dy = b[0] - a[0], b[1] - a[1]
        length = math.hypot(dx, dy)
        if length < 1e-4:
            return
        nx, ny = -dy / length * thick / 2, dx / length * thick / 2
        self.quad(((a[0] + nx, a[1] + ny), (b[0] + nx, b[1] + ny),
                   (b[0] - nx, b[1] - ny), (a[0] - nx, a[1] - ny)), (color,) * 4)

    def flush(self):
        if not self.rows:
            return
        self.program.int("uUseTex", 0)
        self.buffer.draw(self.rows, GL_TRIANGLES)
        self.rows = []

    def dim(self, alpha):
        self.rect(0, 0, SCREEN_W, SCREEN_H, (0.0, 0.02, 0.04, alpha))

    # ---------- النصوص ----------
    def text_texture(self, string, size):
        key = (string, size)
        entry = self.textures.pop(key, None)
        if entry is None:
            if len(self.textures) >= self.MAX_TEXTURES:
                # حذف أقدم الخامات استخدامًا
                for old in list(self.textures)[:self.MAX_TEXTURES // 4]:
                    glDeleteTextures(1, [self.textures.pop(old)[0]])
            surface = self.loc.render(string, size)
            w, h = surface.get_size()
            pixels = pygame.image.tostring(surface, "RGBA", False)
            tex = glGenTextures(1)
            glActiveTexture(GL_TEXTURE0)
            glBindTexture(GL_TEXTURE_2D, tex)
            glPixelStorei(GL_UNPACK_ALIGNMENT, 1)
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, pixels)
            for name, value in ((GL_TEXTURE_MIN_FILTER, GL_LINEAR), (GL_TEXTURE_MAG_FILTER, GL_LINEAR),
                                (GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE), (GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)):
                glTexParameteri(GL_TEXTURE_2D, name, value)
            entry = (tex, w, h)
        self.textures[key] = entry  # الأحدث في آخر القاموس
        return entry

    def text(self, string, x, y, size=24, color=UI_WHITE, align="center", max_w=None):
        # x حسب المحاذاة و y منتصف السطر
        if not string:
            return
        self.flush()
        tex, w, h = self.text_texture(string, size)
        if max_w is not None and w > max_w:
            h, w = h * max_w / w, max_w
        left = x if align == "left" else x - w if align == "right" else x - w / 2
        left, top = round(left), round(y - h / 2)
        glActiveTexture(GL_TEXTURE0)
        glBindTexture(GL_TEXTURE_2D, tex)
        self.program.int("uUseTex", 1)
        corners = ((left, top, 0, 0), (left + w, top, 1, 0), (left + w, top + h, 1, 1), (left, top + h, 0, 1))
        for offset, tint in ((2, (0.0, 0.0, 0.0, 0.7 * color[3])), (0, color)):
            rows = [(corners[i][0] + offset, corners[i][1] + offset, corners[i][2], corners[i][3], *tint)
                    for i in (0, 1, 2, 0, 2, 3)]
            self.buffer.draw(rows, GL_TRIANGLES)

    def label(self, key, x, y, size=24, color=UI_WHITE, align="center", max_w=None):
        self.text(self.loc.text(key), x, y, size, color, align, max_w)

    def name_of(self, spec):
        return spec.name_ar if self.loc.lang == "ar" else spec.name_en

    # ---------- الأزرار والأشرطة ----------
    def button(self, string, x, y, w, h, size=26, enabled=True, selected=False):
        if not enabled:
            self.round_rect(x, y, w, h, (0.16, 0.17, 0.18, 0.75))
            self.text(string, x + w / 2, y + h / 2, size, (0.45, 0.47, 0.5, 1.0), max_w=w - 12)
            return False
        index = self.index
        self.index += 1
        mx, my = self.inp.mouse_pos
        hover = x <= mx < x + w and y <= my < y + h
        if hover and not self.keyboard:
            self.focus = index
        focused = self.keyboard and self.focus == index
        active = hover or focused
        pressed = hover and 1 in self.inp.buttons
        color = UI_BUTTON
        if pressed:
            color = (0.72, 0.50, 0.10, 1.0)
        elif active:
            color = (0.28, 0.36, 0.44, 0.96)
        elif selected:
            color = (0.30, 0.24, 0.08, 0.95)
        self.round_rect(x, y, w, h, color)
        if active or selected:
            self.frame(x + 3, y + 3, w - 6, h - 6, UI_GOLD)
        self.text(string, x + w / 2, y + h / 2, size, max_w=w - 12)
        entered = focused and self.inp.tapped(pygame.KSCAN_RETURN, pygame.KSCAN_KP_ENTER)
        if (hover and 1 in self.inp.clicked) or entered:
            self.sounds.play("click")
            return True
        return False

    def bar(self, x, y, w, h, value, color=None, alpha=1.0):
        value = min(1.0, max(0.0, value))
        if color is None:
            color = UI_GREEN if value > 0.5 else UI_GOLD if value > 0.25 else UI_RED
        self.rect(x, y, w, h, (0.0, 0.0, 0.0, 0.6 * alpha))
        self.rect(x + 2, y + 2, (w - 4) * value, h - 4, (color[0], color[1], color[2], alpha))
        self.frame(x, y, w, h, (1.0, 1.0, 1.0, 0.25 * alpha), 1)

    def toast(self):
        if self.toast_key and time.time() < self.toast_until:
            self.round_rect(SCREEN_W / 2 - 220, 622, 440, 44, (0.4, 0.06, 0.05, 0.95))
            self.label(self.toast_key, SCREEN_W / 2, 644, 26)

    def header(self, key):
        self.dim(0.62)
        self.label(key, SCREEN_W / 2, 62, 52, UI_GOLD)
        coins = "%s: %d" % (self.loc.text("coins"), self.save.data["coins"])
        self.text(coins, SCREEN_W - 36, 62, 28, UI_GOLD, "right")

    # ========================================================
    # واجهة اللعب أثناء المرحلة
    # ========================================================
    def hud(self, session, dt):
        if session is not self.hud_session:
            self.hud_session, self.hint_time = session, 0.0
        self.screen_name = ""  # القائمة القادمة تبدأ بتركيز جديد
        self.hint_time += dt
        player = session.player
        now = pygame.time.get_ticks() / 1000.0
        ratio = clamp01(player.health / player.max_health)
        self.damage_overlay(player, float(ratio), now)
        if session.state == "playing":
            self.crosshair(session)
            self.alerts(player, now)
        self.vitals(player, float(ratio))
        self.ammo_panel(player)
        self.mission_panel(session)
        self.compass(session)
        self.minimap(session, now)
        # رسالة منتصف الشاشة (التلقيم له تنبيه مستقل)
        if session.message_time > 0 and session.message != "reloading":
            alpha = min(1.0, session.message_time * 2.0)
            self.label(session.message, SCREEN_W / 2, SCREEN_H * 0.27, 38,
                       (1.0, 0.86, 0.4, alpha), max_w=SCREEN_W - 100)
        if session.number == 1 and self.hint_time < 9.0:
            alpha = min(1.0, 9.0 - self.hint_time)
            self.label("ctrl_hint", SCREEN_W / 2, SCREEN_H - 130, 22,
                       (0.9, 0.94, 1.0, alpha), max_w=700)

    def damage_overlay(self, player, ratio, now):
        power = player.damage_flash * 0.55
        if ratio < 0.25 and not player.dead:
            power += 0.22 + 0.14 * math.sin(now * 6.0)
        if power <= 0.01:
            return
        red, clear = (0.75, 0.0, 0.0, min(0.75, power)), (0.75, 0.0, 0.0, 0.0)
        e, w, h = 150, SCREEN_W, SCREEN_H
        outer = ((0, 0), (w, 0), (w, h), (0, h))
        inner = ((e, e), (w - e, e), (w - e, h - e), (e, h - e))
        for i in range(4):
            j = (i + 1) % 4
            self.quad((outer[i], outer[j], inner[j], inner[i]), (red, red, clear, clear))

    def crosshair(self, session):
        player = session.player
        cx, cy = SCREEN_W / 2, SCREEN_H / 2
        # تحويل الانتشار من درجات إلى بكسلات حسب مجال الرؤية
        spread = math.tan(math.radians(player.current_spread()))
        gap = 4.0 + spread / math.tan(math.radians(session.camera.fov) / 2) * SCREEN_H / 2
        gap += player.move_amount * 4.0
        color = (1.0, 1.0, 1.0, 0.9)
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            a = (cx + dx * gap, cy + dy * gap)
            b = (cx + dx * (gap + 10), cy + dy * (gap + 10))
            self.line(a, b, (0.0, 0.0, 0.0, 0.6), 4.0)
            self.line(a, b, color, 2.0)
        self.rect(cx - 1, cy - 1, 2, 2, color)
        if session.hit_marker > 0:
            alpha = min(1.0, session.hit_marker / 0.15)
            for dx, dy in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
                self.line((cx + dx * 7, cy + dy * 7), (cx + dx * 17, cy + dy * 17),
                          (1.0, 0.3, 0.25, alpha), 3.0)

    def alerts(self, player, now):
        weapon = player.weapon
        cx, y = SCREEN_W / 2, SCREEN_H / 2 + 90
        if weapon.reloading:
            self.label("reloading", cx, y, 26)
            self.bar(cx - 90, y + 20, 180, 10, weapon.progress(), UI_GOLD)
        elif weapon.ammo <= max(1, weapon.spec.mag // 4):
            alpha = 0.45 + 0.55 * abs(math.sin(now * 5.0))
            self.label("low_ammo", cx, y, 28, (1.0, 0.35, 0.25, alpha))

    def vitals(self, player, ratio):
        x, y = 30, SCREEN_H - 78
        low = ratio <= 0.3
        self.round_rect(x - 12, y - 38, 320, 104, UI_PANEL)
        self.label("health", x, y - 18, 22, UI_GREY, "left")
        self.text(str(int(math.ceil(player.health))), x + 296, y - 18, 30,
                  UI_RED if low else UI_WHITE, "right")
        self.bar(x, y + 4, 296, 22, ratio, UI_RED if low else UI_GREEN)
        # طاقة الجري تبهت عندما تكون ممتلئة
        stamina = player.stamina / 100.0
        alpha = 0.25 if stamina >= 0.999 else 1.0
        color = (0.9, 0.45, 0.15, 1.0) if player.exhausted else (0.3, 0.68, 1.0, 1.0)
        self.bar(x, y + 36, 296, 12, stamina, color, alpha)

    def ammo_panel(self, player):
        weapon = player.weapon
        spec = weapon.spec
        right = SCREEN_W - 30
        self.round_rect(right - 268, SCREEN_H - 132, 280, 120, UI_PANEL)
        low = weapon.ammo <= max(1, spec.mag // 4)
        self.text("/ %d" % weapon.reserve, right - 8, SCREEN_H - 48, 32, UI_GREY, "right")
        self.text(str(weapon.ammo), right - 110, SCREEN_H - 52, 66, UI_RED if low else UI_WHITE, "right")
        kind = spec.kind_ar if self.loc.lang == "ar" else spec.kind_en
        self.text("%s - %s" % (self.name_of(spec), kind), right - 8, SCREEN_H - 108, 22,
                  UI_GOLD, "right", max_w=250)
        # خانتا السلاحين
        for i, slot_weapon in enumerate(player.weapons):
            x, y = SCREEN_W / 2 - 176 + i * 182, SCREEN_H - 66
            current = i == player.slot
            self.round_rect(x, y, 170, 48, (0.22, 0.18, 0.06, 0.9) if current else UI_PANEL)
            if current:
                self.frame(x - 2, y - 2, 174, 52, UI_GOLD, 3)
            self.text(str(i + 1), x + 12, y + 24, 20, UI_GREY, "left")
            self.text(self.name_of(slot_weapon.spec), x + 94, y + 24, 22,
                      UI_WHITE if current else UI_GREY, max_w=130)

    def mission_panel(self, session):
        coins = self.save.data["coins"]
        if session.state not in ("won", "lost"):
            coins += session.coins_earned
        self.round_rect(16, 14, 300, 112, UI_PANEL)
        lines = (("level", session.number, UI_WHITE), ("enemies", session.enemies_left(), UI_WHITE),
                 ("coins", coins, UI_GOLD))
        for i, (key, value, color) in enumerate(lines):
            self.text("%s: %d" % (self.loc.text(key), value), 32, 35 + i * 34, 24, color, "left", max_w=270)
        objective = "obj_flag" if session.cleared else "obj_kill"
        self.label(objective, SCREEN_W / 2, 92, 24, UI_GOLD if session.cleared else UI_WHITE, max_w=430)

    def compass(self, session):
        cx, half, y = SCREEN_W / 2, 210, 14
        yaw = session.camera.yaw
        self.round_rect(cx - half - 8, y, half * 2 + 16, 36, UI_PANEL)
        self.rect(cx - 1, y, 2, 8, UI_GOLD)
        marks = (("N", 0.0), ("E", -math.pi / 2), ("S", math.pi), ("W", math.pi / 2))
        for step in range(24):
            offset = -angle_diff(step * TAU / 24, yaw)
            if abs(offset) < math.pi / 2:
                self.rect(cx + offset / (math.pi / 2) * half - 1, y + 27, 2, 6, (1.0, 1.0, 1.0, 0.4))
        for letter, bearing in marks:
            offset = -angle_diff(bearing, yaw)
            if abs(offset) < math.pi / 2:
                self.text(letter, cx + offset / (math.pi / 2) * half, y + 16, 20)
        flag, pos = session.world.flag_pos, session.player.pos
        dx, dz = float(flag[0] - pos[0]), float(flag[2] - pos[2])
        offset = -angle_diff(math.atan2(dx, dz), yaw)
        x = cx + max(-1.0, min(1.0, offset / (math.pi / 2))) * half
        self.triangle((x - 8, y + 36), (x + 8, y + 36), (x, y + 24), UI_GOLD)
        self.text("%d m" % math.hypot(dx, dz), x, y + 48, 18, UI_GOLD)

    def minimap(self, session, now):
        size = 190
        left, top = SCREEN_W - size - 16, 14
        cx, cy = left + size / 2, top + size / 2
        scale = size / 2 / MAP_HALF

        def to_map(pos):
            # الشمال (+Z) لأعلى و +X إلى اليسار ليطابق يمين الكاميرا
            x = max(-MAP_HALF, min(MAP_HALF, float(pos[0])))
            z = max(-MAP_HALF, min(MAP_HALF, float(pos[2])))
            return cx - x * scale, cy - z * scale

        self.rect(left, top, size, size, (0.04, 0.08, 0.07, 0.62))
        for c in session.world.colliders:
            if c.height >= 3.0:
                self.rect(cx - c.x1 * scale, cy - c.z1 * scale, (c.x1 - c.x0) * scale,
                          (c.z1 - c.z0) * scale, (0.6, 0.65, 0.68, 0.35))
        self.frame(left, top, size, size, (1.0, 1.0, 1.0, 0.4))
        fx, fy = to_map(session.world.flag_pos)
        r = 6.0 + math.sin(now * 5.0)
        self.quad(((fx, fy - r), (fx + r, fy), (fx, fy + r), (fx - r, fy)), (UI_GOLD,) * 4)
        for enemy in session.enemies:
            if not enemy.dead:
                x, y = to_map(enemy.pos)
                self.round_rect(x - 3, y - 3, 6, 6, UI_RED, 3, 2)
        for tank in session.tanks:
            if not tank.dead:
                x, y = to_map(tank.pos)
                self.rect(x - 5, y - 5, 10, 10, UI_RED)
                self.frame(x - 5, y - 5, 10, 10, UI_WHITE, 1)
        # سهم اللاعب باتجاه نظره
        px, py = to_map(session.player.pos)
        forward = forward_from(session.camera.yaw)
        dx, dy = -float(forward[0]), -float(forward[2])
        tip = (px + dx * 10, py + dy * 10)
        back = (px - dx * 3, py - dy * 3)
        for side in (1, -1):
            wing = (px - dx * 7 - dy * 6 * side, py - dy * 7 + dx * 6 * side)
            self.triangle(tip, wing, back, (0.35, 0.9, 1.0, 1.0))

    # ========================================================
    # القوائم: كل دالة ترسم وتعيد اسم الإجراء أو None
    # ========================================================
    def main_menu(self):
        self.screen("main")
        self.dim(0.28)
        self.rect(0, 0, 470, SCREEN_H, (0.02, 0.04, 0.06, 0.82))
        self.rect(470, 0, 4, SCREEN_H, UI_GOLD)
        self.text(GAME_TITLE, 235, 92, 68, UI_GOLD, max_w=430)
        action = None
        entries = (("play", "play"), ("levels", "levels"), ("weapon_shop", "weapons"),
                   ("char_shop", "chars"), ("settings", "settings"), ("quit", "quit"))
        for i, (key, result) in enumerate(entries):
            if self.button(self.loc.text(key), 75, 176 + i * 74, 320, 58, 30):
                action = result
        if action == "levels":
            self.open_levels()
        data = self.save.data
        self.round_rect(SCREEN_W - 340, SCREEN_H - 130, 310, 100, UI_PANEL)
        self.text("%s: %d" % (self.loc.text("coins"), data["coins"]),
                  SCREEN_W - 185, SCREEN_H - 102, 30, UI_GOLD)
        self.text("%s: %d / %d" % (self.loc.text("level"), data["unlocked"], TOTAL_LEVELS),
                  SCREEN_W - 185, SCREEN_H - 58, 26)
        self.text("%s: %d" % (self.loc.text("level"), self.level), 235, 645, 24, UI_GREY)
        return action

    def level_select(self):
        self.screen("levels", 5)
        self.header("levels")
        unlocked = self.save.data["unlocked"]
        per = self.LEVELS_PER_PAGE
        pages = (TOTAL_LEVELS + per - 1) // per
        action = None
        start = self.page * per + 1
        for i, number in enumerate(range(start, min(start + per, TOTAL_LEVELS + 1))):
            x, y = 330 + (i % 5) * 128, 130 + (i // 5) * 108
            if number <= unlocked:
                if self.button(str(number), x, y, 108, 90, 36, selected=number == self.level):
                    self.level = number
                    action = "play"
            else:
                self.button(str(number), x, y, 108, 90, 24, enabled=False)
                for a, b in (((x + 76, y + 10), (x + 96, y + 30)), ((x + 96, y + 10), (x + 76, y + 30))):
                    self.line(a, b, (0.8, 0.3, 0.25, 0.9), 4.0)
        if self.button("<", 330, 576, 108, 52, 34, enabled=self.page > 0):
            self.page -= 1
        self.text("%d / %d" % (self.page + 1, pages), SCREEN_W / 2, 602, 30)
        if self.button(">", 842, 576, 108, 52, 34, enabled=self.page < pages - 1):
            self.page += 1
        if self.button(self.loc.text("back"), 36, 640, 200, 52) or self.escape():
            action = "back"
        return action

    def open_levels(self):
        # تفتح الصفحة التي فيها المرحلة المختارة
        self.page = (self.level - 1) // self.LEVELS_PER_PAGE

    # ---------- الشراء ----------
    def buy(self, owned_key, key, price):
        data = self.save.data
        if data["coins"] < price:
            self.toast_key, self.toast_until = "no_coins", time.time() + 2.0
            return
        data["coins"] -= price
        data[owned_key].append(key)
        self.save.save()
        self.sounds.play("buy")

    def equip(self, key, slot):
        loadout = list(self.save.data["loadout"])
        other = 1 - slot
        if loadout[other] == key:  # تبديل الخانتين حتى لا يتكرر السلاح
            loadout[other] = loadout[slot]
        loadout[slot] = key
        self.save.data["loadout"] = loadout
        self.save.save()

    def card(self, x, y, w, h, title, highlight):
        self.round_rect(x, y, w, h, UI_PANEL, 12)
        if highlight:
            self.frame(x + 4, y + 4, w - 8, h - 8, UI_GOLD, 3)
        self.text(title, x + w / 2, y + 40, 32, UI_GOLD, max_w=w - 20)

    def stat(self, x, y, w, key, value):
        self.label(key, x + 14, y, 19, UI_GREY, "left", max_w=w - 100)
        self.text(value, x + w - 14, y, 21, UI_WHITE, "right")

    def weapon_shop(self):
        self.screen("weapons", 2)
        self.header("weapon_shop")
        data = self.save.data
        w, gap = 232, 12
        best_damage = max(s.damage * s.pellets for s in WEAPONS.values())
        best_rate = max(s.fire_rate for s in WEAPONS.values())
        for i, (key, spec) in enumerate(WEAPONS.items()):
            x, y = 36 + i * (w + gap), 118
            slot = data["loadout"].index(key) if key in data["loadout"] else -1
            owned = key in data["weapons"]
            self.card(x, y, w, 500, self.name_of(spec), slot >= 0)
            self.text(spec.kind_ar if self.loc.lang == "ar" else spec.kind_en,
                      x + w / 2, y + 80, 22, UI_GREY, max_w=w - 20)
            damage = "%d x%d" % (spec.damage, spec.pellets) if spec.pellets > 1 else "%d" % spec.damage
            self.stat(x, y + 130, w, "damage", damage)
            self.bar(x + 14, y + 146, w - 28, 10, spec.damage * spec.pellets / best_damage, UI_GOLD)
            self.stat(x, y + 186, w, "fire_rate", "%g" % spec.fire_rate)
            self.bar(x + 14, y + 202, w - 28, 10, spec.fire_rate / best_rate, UI_GOLD)
            self.stat(x, y + 244, w, "mag", "%d / %d" % (spec.mag, spec.reserve))
            if owned:
                self.label("owned", x + w / 2, y + 312, 26, UI_GREEN)
                if slot >= 0:
                    status = "%s - %s %d" % (self.loc.text("in_use"), self.loc.text("slot"), slot + 1)
                    self.text(status, x + w / 2, y + 354, 21, UI_GOLD, max_w=w - 20)
                self.label("select", x + w / 2, y + 400, 21, UI_GREY)
                for s in (0, 1):
                    string = "%s %d" % (self.loc.text("slot"), s + 1)
                    if self.button(string, x + 12 + s * 108, y + 428, 100, 52, 20, selected=slot == s):
                        self.equip(key, s)
            else:
                self.text("%s: %d" % (self.loc.text("price"), spec.price), x + w / 2, y + 340, 26,
                          UI_GOLD if data["coins"] >= spec.price else UI_RED, max_w=w - 20)
                if self.button(self.loc.text("buy"), x + 12, y + 428, w - 24, 52):
                    self.buy("weapons", key, spec.price)
        self.toast()
        if self.button(self.loc.text("back"), 36, 640, 200, 52) or self.escape():
            return "back"
        return None

    def char_shop(self):
        self.screen("chars")
        self.header("char_shop")
        data = self.save.data
        w, gap = 232, 12
        for i, (key, spec) in enumerate(CHARACTERS.items()):
            x, y = 36 + i * (w + gap), 118
            owned = key in data["characters"]
            used = data["character"] == key
            self.card(x, y, w, 500, self.name_of(spec), used)
            # صورة رمزية مبسطة للشخصية
            shirt = (*spec.outfit.vest[:3], 1.0)
            mid = x + w / 2
            self.round_rect(mid - 28, y + 84, 56, 56, (0.74, 0.55, 0.42, 1.0), 28)
            self.round_rect(mid - 32, y + 78, 64, 24, (0.25, 0.30, 0.20, 1.0), 12)
            self.round_rect(mid - 52, y + 146, 104, 92, shirt, 20)
            self.stat(x, y + 274, w, "health", str(spec.health))
            self.bar(x + 14, y + 290, w - 28, 10, spec.health / 130.0, UI_GREEN)
            self.stat(x, y + 326, w, "speed", "%d%%" % round(spec.speed * 100))
            self.bar(x + 14, y + 342, w - 28, 10, spec.speed / 1.10, (0.3, 0.68, 1.0, 1.0))
            if owned:
                self.label("in_use" if used else "owned", mid, y + 388, 26, UI_GOLD if used else UI_GREEN)
                if self.button(self.loc.text("in_use" if used else "select"), x + 12, y + 428,
                               w - 24, 52, selected=used) and not used:
                    data["character"] = key
                    self.save.save()
            else:
                self.text("%s: %d" % (self.loc.text("price"), spec.price), mid, y + 388, 26,
                          UI_GOLD if data["coins"] >= spec.price else UI_RED, max_w=w - 20)
                if self.button(self.loc.text("buy"), x + 12, y + 428, w - 24, 52):
                    self.buy("characters", key, spec.price)
        self.toast()
        if self.button(self.loc.text("back"), 36, 640, 200, 52) or self.escape():
            return "back"
        return None

    def settings_menu(self):
        self.screen("settings")
        self.header("settings")
        settings = self.save.data["settings"]
        action = None
        changed = False
        self.round_rect(270, 120, 740, 496, UI_PANEL, 14)
        keys = ("sound", "difficulty", "sensitivity", "quality", "language", "aim_assist")
        for i, key in enumerate(keys):
            y = 144 + i * 78
            self.label(key, 310, y + 28, 28, UI_WHITE, "left", max_w=340)
            if key == "sensitivity":
                if self.button("-", 670, y, 70, 56, 34) and settings[key] > 1:
                    settings[key] -= 1
                    changed = True
                self.text(str(settings[key]), 820, y + 28, 32, UI_GOLD)
                if self.button("+", 900, y, 70, 56, 34) and settings[key] < 10:
                    settings[key] += 1
                    changed = True
                continue
            if key in ("sound", "aim_assist"):
                value = "on" if settings[key] else "off"
            elif key == "language":
                value = "lang_name"
            else:
                value = settings[key]
            if not self.button(self.loc.text(value), 670, y, 300, 56):
                continue
            changed = True
            if key in ("sound", "aim_assist"):
                settings[key] = not settings[key]
                if key == "sound":
                    self.sounds.enabled = settings[key]
            elif key == "difficulty":
                order = list(DIFFICULTY)
                settings[key] = order[(order.index(settings[key]) + 1) % len(order)]
            elif key == "quality":
                order = list(QUALITY_PRESETS)
                settings[key] = order[(order.index(settings[key]) + 1) % len(order)]
                action = "quality_changed"  # الحلقة الرئيسية تعيد البناء
            else:
                self.loc.set_language("en" if self.loc.lang == "ar" else "ar")
                settings[key] = self.loc.lang
        if changed:
            self.save.save()
        if self.button(self.loc.text("back"), 36, 640, 200, 52) or self.escape():
            action = action or "back"
        return action

    def pause_menu(self):
        self.screen("paused")
        self.dim(0.5)
        self.round_rect(430, 170, 420, 390, UI_PANEL, 16)
        self.label("paused", SCREEN_W / 2, 225, 52, UI_GOLD)
        action = None
        for i, (key, result) in enumerate((("resume", "resume"), ("settings", "settings"),
                                           ("main_menu", "main"))):
            if self.button(self.loc.text(key), 480, 290 + i * 80, 320, 60, 30):
                action = result
        if self.escape() or self.inp.tapped(pygame.KSCAN_P):
            action = "resume"
        return action

    def result_screen(self, session):
        self.screen("result")
        won = session.state == "won"
        self.dim(0.68)
        self.round_rect(390, 100, 500, 540, UI_PANEL, 16)
        self.label("victory" if won else "defeat", SCREEN_W / 2, 170, 64, UI_GOLD if won else UI_RED)
        lines = (("kills", session.kills), ("earned", session.coins_earned),
                 ("coins", self.save.data["coins"]))
        for i, (key, value) in enumerate(lines):
            self.text("%s: %d" % (self.loc.text(key), value), SCREEN_W / 2, 255 + i * 48, 30, max_w=460)
        buttons = [("retry", "retry"), ("main_menu", "main")]
        if won and session.number < TOTAL_LEVELS:
            buttons.insert(0, ("next", "next"))
        action = None
        for i, (key, result) in enumerate(buttons):
            if self.button(self.loc.text(key), 480, 408 + i * 72, 320, 58, 28):
                action = result
        if self.escape():
            action = "main"
        return action

    def loading(self, progress):
        self.rect(0, 0, SCREEN_W, SCREEN_H, (0.03, 0.05, 0.07, 1.0))

# ============================================================
# 11) الحلقة الرئيسية والرسم والظلال وتشغيل اللعبة
# ============================================================
class Game:
    def __init__(self):
        self.session = None
        self.menu_world = None
        self.assets = None
        self.textures = None
        self.shadow = None
        self.ui = None
        self.programs = []
        self.sky_vao = None
        self.state = "menu"
        self.settings_from = "menu"
        self.running = True
        self.time = 0.0
        self.orbit = 0.0
        self.create_window()
        self.clock = pygame.time.Clock()
        self.inp = InputController()
        self.save = SaveData()
        settings = self.save.data["settings"]
        self.loc = Localizer()
        self.loc.set_language(settings["language"])
        self.sounds = SoundManager()
        self.sounds.enabled = settings["sound"]
        self.textures = TextureLibrary()
        self.create_programs()
        self.renderer = Renderer(self.textures)
        self.ui = UserInterface(self.ui_program, self.loc, self.sounds, self.save)
        self.sky_vao = glGenVertexArrays(1)  # مطلوب في core حتى بدون رؤوس
        self.load_textures()
        self.assets = Assets(self.textures, self.sounds)
        self.make_shadow()
        self.make_menu_world()

    # ---------- التهيئة ----------
    def create_window(self):
        pygame.mixer.pre_init(SAMPLE_RATE, -16, 2, 512)
        pygame.init()
        for attribute, value in ((pygame.GL_CONTEXT_MAJOR_VERSION, 3), (pygame.GL_CONTEXT_MINOR_VERSION, 3),
                                 (pygame.GL_CONTEXT_PROFILE_MASK, pygame.GL_CONTEXT_PROFILE_CORE),
                                 (pygame.GL_CONTEXT_FLAGS, pygame.GL_CONTEXT_FORWARD_COMPATIBLE_FLAG),
                                 (pygame.GL_DEPTH_SIZE, 24)):
            pygame.display.gl_set_attribute(attribute, value)
        flags = pygame.OPENGL | pygame.DOUBLEBUF
        error = None
        # المحاولة مع تنعيم الحواف والمزامنة الرأسية ثم بدونهما
        for samples, vsync in ((4, 1), (0, 1), (0, 0)):
            pygame.display.gl_set_attribute(pygame.GL_MULTISAMPLEBUFFERS, 1 if samples else 0)
            pygame.display.gl_set_attribute(pygame.GL_MULTISAMPLESAMPLES, samples)
            try:
                pygame.display.set_mode((SCREEN_W, SCREEN_H), flags, vsync=vsync)
                break
            except pygame.error as exc:
                error = exc
        else:
            print("Could not create an OpenGL 3.3 core context:", error)
            pygame.quit()
            sys.exit(1)
        pygame.display.set_caption(GAME_TITLE)
        glEnable(GL_DEPTH_TEST)
        glDepthFunc(GL_LEQUAL)
        # بدون اقتطاع: الشيدر يضيء الوجهين (ورق الشجر والعشب والعلم)
        glDisable(GL_CULL_FACE)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

    def create_programs(self):
        sources = (("scene", SCENE_VS, SCENE_FS), ("shadow", SCENE_VS, SHADOW_FS), ("sky", SKY_VS, SKY_FS),
                   ("particle", PARTICLE_VS, PARTICLE_FS), ("ui", UI_VS, UI_FS), ("line", LINE_VS, LINE_FS))
        for name, vertex, fragment in sources:
            try:
                program = ShaderProgram(vertex, fragment)
            except RuntimeError as error:
                print("Shader '%s' failed to build:\n%s" % (name, error))
                pygame.quit()
                sys.exit(1)
            setattr(self, name + "_program", program)
            self.programs.append(program)

    def preset(self):
        return QUALITY_PRESETS[self.save.data["settings"]["quality"]]

    def draw_loading(self, progress):
        glBindFramebuffer(GL_FRAMEBUFFER, 0)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        self.ui.begin()
        self.ui.loading(progress)
        self.ui.end()
        pygame.display.flip()
        self.inp.poll(False)
        if self.inp.quit_requested:
            self.running = False

    def load_textures(self):
        self.draw_loading(0.0)
        for progress in self.textures.build_steps(self.preset()["tex"]):
            self.draw_loading(progress)

    def make_shadow(self):
        if self.shadow is not None:
            self.shadow.release()
        # بحجم صفر تبقى خامة وهمية صغيرة حتى يظل sampler الظل صالحًا
        self.shadow = ShadowMap(self.preset()["shadow"])

    def make_menu_world(self):
        # خلفية القوائم عالم فقط بدون جلسة: أخف ولا يوجد أعداء يهاجمون
        if self.menu_world is not None:
            self.menu_world.release()
        self.menu_world = World(self.save.data["unlocked"], self.preset())

    def rebuild_quality(self):
        self.load_textures()
        self.make_shadow()
        self.make_menu_world()
        if self.session is not None:
            # نستبدل العالم فقط حتى لا يضيع تقدم اللاعب في المرحلة
            self.session.world.release()
            self.session.world = World(self.session.number, self.preset())
            for enemy in self.session.enemies:
                enemy.path, enemy.cover, enemy.goal = [], None, None
            for tank in self.session.tanks:
                tank.path = []

    # ---------- الجلسة ----------
    def release_session(self):
        if self.session is None:
            return
        effects = self.session.effects
        self.session.release()
        for item in (effects.disk, effects.casing_model, effects.chip_model):
            item.release()
        for buffer in (effects.point_buffer, effects.line_buffer):
            glDeleteVertexArrays(1, [buffer.vao])
            glDeleteBuffers(1, [buffer.vbo])
        self.session = None

    def start_level(self, number):
        self.draw_loading(0.5)
        self.release_session()
        self.session = GameSession(number, self.assets, self.save)
        self.ui.level = number
        self.state = "play"
        self.inp.capture(True)
        self.clock.tick()  # لا نحسب زمن البناء ضمن أول إطار

    def to_menu(self):
        self.release_session()
        self.state = "menu"
        self.inp.capture(False)

    # ========================================================
    # رسم المشهد ثلاثي الأبعاد
    # ========================================================
    def draw_casters(self, world, frustum, eye, shadow_pass):
        if self.session is not None:
            self.session.draw_solid(self.renderer, frustum, eye, shadow_pass)
        else:
            world.draw(self.renderer, frustum, eye, shadow_pass)

    def render_scene(self, world, view, fov, eye, center):
        proj = mat_perspective(fov, SCREEN_W / SCREEN_H, 0.1, 500.0)
        view_proj = proj @ view
        light_vp = mat_identity()
        shadow_on = self.shadow.size > 0
        glDisable(GL_BLEND)
        glEnable(GL_DEPTH_TEST)
        glDepthMask(GL_TRUE)

        # 1) تمريرة الظلال
        if shadow_on:
            light_vp = self.shadow.light_matrix(center, world.sun_dir)
            glBindFramebuffer(GL_FRAMEBUFFER, self.shadow.fbo)
            glViewport(0, 0, self.shadow.size, self.shadow.size)
            glClear(GL_DEPTH_BUFFER_BIT)
            glEnable(GL_POLYGON_OFFSET_FILL)
            glPolygonOffset(1.5, 3.0)
            program = self.shadow_program
            self.renderer.begin(program)
            program.mat4("uViewProj", light_vp)
            program.mat4("uLightVP", light_vp)
            program.float("uTime", self.time)
            program.int("uAlbedo", 0)
            self.draw_casters(world, Frustum(light_vp), eye, True)
            glDisable(GL_POLYGON_OFFSET_FILL)
            glBindFramebuffer(GL_FRAMEBUFFER, 0)

        glViewport(0, 0, SCREEN_W, SCREEN_H)
        glClearColor(*world.fog_color, 1.0)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        glActiveTexture(GL_TEXTURE2)
        glBindTexture(GL_TEXTURE_2D, self.shadow.texture)
        glActiveTexture(GL_TEXTURE3)
        glBindTexture(GL_TEXTURE_2D, self.textures.ids["clouds"][0])

        # 2) السماء والسحاب
        glDisable(GL_DEPTH_TEST)
        glDepthMask(GL_FALSE)
        sky = self.sky_program
        sky.use()
        sky.mat4("uInvViewProj", np.linalg.inv(view_proj).astype(np.float32))
        sky.vec3("uCamPos", eye)
        sky.vec3("uSunDir", world.sun_dir)
        sky.vec3("uZenith", world.zenith)
        sky.vec3("uFogColor", world.fog_color)
        sky.float("uTime", self.time)
        sky.int("uClouds", 3)
        glBindVertexArray(self.sky_vao)
        glDrawArrays(GL_TRIANGLES, 0, 3)
        glBindVertexArray(0)
        glEnable(GL_DEPTH_TEST)
        glDepthMask(GL_TRUE)

        # 3) الأجسام الصلبة (المزج لثقوب الرصاص وتلاشي الجثث)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        scene = self.scene_program
        self.renderer.begin(scene)
        scene.mat4("uViewProj", view_proj)
        scene.mat4("uLightVP", light_vp)
        scene.vec3("uCamPos", eye)
        scene.vec3("uSunDir", world.sun_dir)
        scene.vec3("uSunColor", world.sun_color)
        scene.vec3("uSkyColor", world.sky_color)
        scene.vec3("uGroundColor", world.ground_color)
        scene.vec3("uFogColor", world.fog_color)
        scene.float("uFogDensity", 1.5 / world.preset["view_dist"])
        scene.float("uTime", self.time)
        scene.int("uShadowOn", 1 if shadow_on else 0)
        scene.float("uShadowTexel", 1.0 / max(self.shadow.size, 1))
        scene.int("uAlbedo", 0)
        scene.int("uNormalRough", 1)
        scene.int("uShadow", 2)
        scene.int("uClouds", 3)
        if self.session is not None:
            self.session.effects.apply_lights(scene, eye)
        else:
            scene.int("uLightCount", 0)
        self.draw_casters(world, Frustum(view_proj), eye, False)
        glBindVertexArray(0)

        # 4) الجزيئات وخطوط الرصاص
        if self.session is not None:
            point_scale = SCREEN_H / (2.0 * math.tan(math.radians(fov) / 2.0))
            self.session.effects.draw_transparent(self.particle_program, self.line_program,
                                                  view_proj, point_scale, eye)
        glDisable(GL_BLEND)

    def render_world(self):
        if self.session is not None:
            camera = self.session.camera
            self.render_scene(self.session.world, camera.view_matrix(), camera.fov,
                              camera.eye, self.session.player.pos)
        else:
            eye = vec3(math.sin(self.orbit) * 48.0, 27.0, math.cos(self.orbit) * 48.0)
            self.render_scene(self.menu_world, mat_look_at(eye, vec3(0, 1, 0)), 62.0, eye, vec3())

    # ========================================================
    # تحديث اللعب والقوائم
    # ========================================================
    def update_play(self, dt):
        if self.inp.tapped(pygame.KSCAN_ESCAPE, pygame.KSCAN_P):
            self.state = "pause"
            self.inp.capture(False)
            self.inp.pressed.clear()  # حتى لا تغلق القائمة في نفس الإطار
            return
        if self.session.state in ("playing", "dying", "celebrate"):
            self.session.update(dt, self.inp)
        if self.session.state in ("won", "lost"):
            if self.session.state == "won":
                self.ui.level = min(TOTAL_LEVELS, self.session.number + 1)
            self.state = "result"
            self.inp.capture(False)
            self.inp.pressed.clear()

    def draw_interface(self, dt):
        ui = self.ui
        ui.begin(self.inp)
        quality_changed = False
        if self.state == "play":
            ui.hud(self.session, dt)
        elif self.state == "menu":
            action = ui.main_menu()
            if action == "play":
                ui.end()
                self.start_level(ui.level)
                return
            if action == "quit":
                self.running = False
            elif action == "settings":
                self.state, self.settings_from = "settings", "menu"
            elif action is not None:
                self.state = action  # levels / weapons / chars
        elif self.state in ("levels", "weapons", "chars"):
            menus = {"levels": ui.level_select, "weapons": ui.weapon_shop, "chars": ui.char_shop}
            action = menus[self.state]()
            if action == "back":
                self.state = "menu"
            elif action == "play":
                ui.end()
                self.start_level(ui.level)
                return
        elif self.state == "settings":
            action = ui.settings_menu()
            if action == "back":
                self.state = self.settings_from
            elif action == "quality_changed":
                quality_changed = True
        elif self.state == "pause":
            action = ui.pause_menu()
            if action == "resume":
                self.state = "play"
                self.inp.capture(True)
            elif action == "settings":
                self.state, self.settings_from = "settings", "pause"
            elif action == "main":
                self.to_menu()
        elif self.state == "result":
            action = ui.result_screen(self.session)
            if action in ("next", "retry"):
                ui.end()
                self.start_level(self.session.number + (1 if action == "next" else 0))
                return
            if action == "main":
                self.to_menu()
        ui.end()
        if quality_changed:
            self.rebuild_quality()

    # ---------- الحلقة ----------
    def run(self):
        while self.running:
            dt = min(self.clock.tick(TARGET_FPS) / 1000.0, MAX_DT)
            self.inp.poll(self.state == "play")
            if self.inp.quit_requested:
                break
            if self.state == "play":
                self.update_play(dt)
            # الوقت يتوقف أثناء الإيقاف المؤقت حتى تتجمد اللعبة
            if not (self.state == "pause" or (self.state == "settings" and self.settings_from == "pause")):
                self.time += dt
                self.orbit += dt * 0.07
            self.render_world()
            self.draw_interface(dt)
            pygame.display.flip()

    # ---------- الإغلاق ----------
    def release(self):
        self.save.save()
        self.release_session()
        if self.menu_world is not None:
            self.menu_world.release()
        if self.assets is not None:
            models = (list(self.assets.weapon_models.values()) + list(self.assets.player_models.values())
                      + self.assets.enemy_models + [self.assets.tank_model, self.assets.shell_model])
            for model in models:
                model.release()
        self.textures.release()
        if self.shadow is not None:
            self.shadow.release()
        self.ui.release()
        glDeleteVertexArrays(1, [self.sky_vao])
        for program in self.programs:
            glDeleteProgram(program.id)


def main():
    game = Game()
    try:
        game.run()
    finally:
        # الحفظ والتحرير حتى لو حدث خطأ أثناء اللعب
        game.release()
        pygame.quit()


if __name__ == "__main__":
    main()