"""Renderer: cairo (antialiased shapes) + OpenCV glow at quarter size, raw frames piped to ffmpeg.

It only replays the frames recorded by engine.physics.Sim. Text placement is checked
against the safe zones (nothing in the bottom 20 % or the right 15 % of the frame)."""
from __future__ import annotations

import math
import random
import subprocess
from pathlib import Path

import cairo
import cv2
import numpy as np

W, H = 1080, 1920
FPS = 30
SAFE_X = int(W * 0.85)   # 918: right 15 % kept clear
SAFE_Y = int(H * 0.80)   # 1536: bottom 20 % kept clear
MARGIN = 28
# Content sits in a centred band [162, 918]: the right 15 % stays clear (platform buttons) and the
# left side mirrors it, so the picture is visually centred on the phone screen.
BAND_L, BAND_R = W - SAFE_X, SAFE_X
BAND_W = BAND_R - BAND_L          # 756
CX, CY = W // 2, 840              # arena centre = frame centre
ARENA_SCALE = (BAND_W / 2 - 8) / 450.0   # simulation units -> pixels (arena size 450 fits the band)
# crowd formats (overflow, saw vs split) fill the screen width; only the outer ring edge reaches under
# the platform buttons on the right, all text stays inside the safe zones
CROWD_SCALE = (W / 2 - 24) / 450.0
TAU = 2 * math.pi


def hex2rgb(h: str):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))


def mix(a, b, t):
    return tuple(x + (y - x) * t for x, y in zip(a, b))


# ------------------------------------------------------------------ backgrounds
def make_background(art: dict, seed: int) -> cairo.ImageSurface:
    rng = random.Random(seed)
    style = art["bg_style"]
    c1, c2 = hex2rgb(art["bg"][0]), hex2rgb(art["bg"][1])
    bw, bh = (W, H + 400) if style in ("stars", "stripes") else (W, H)
    s = cairo.ImageSurface(cairo.FORMAT_ARGB32, bw, bh)
    c = cairo.Context(s)
    g = cairo.LinearGradient(0, 0, 0, bh)
    g.add_color_stop_rgb(0, *c1)
    g.add_color_stop_rgb(1, *c2)
    c.set_source(g)
    c.paint()
    acc = hex2rgb(art["accent"])
    if style == "stars":
        for _ in range(420):
            x, y, r = rng.uniform(0, bw), rng.uniform(0, bh), rng.choice([0.8, 1.0, 1.3, 1.8, 2.4])
            c.set_source_rgba(1, 1, 1, rng.uniform(0.25, 0.9))
            c.arc(x, y, r, 0, TAU); c.fill()
        for _ in range(4):
            x, y = rng.uniform(0, bw), rng.uniform(0, bh)
            rg = cairo.RadialGradient(x, y, 0, x, y, rng.uniform(200, 420))
            col = hex2rgb(rng.choice(art["palette"]))
            rg.add_color_stop_rgba(0, *col, 0.12); rg.add_color_stop_rgba(1, *col, 0)
            c.set_source(rg); c.paint()
    elif style == "grid":
        c.set_source_rgba(1, 1, 1, 0.10); c.set_line_width(1)
        for x in range(0, bw, 40):
            c.move_to(x + 0.5, 0); c.line_to(x + 0.5, bh)
        for y in range(0, bh, 40):
            c.move_to(0, y + 0.5); c.line_to(bw, y + 0.5)
        c.stroke()
        c.set_source_rgba(1, 1, 1, 0.22); c.set_line_width(1.5)
        for x in range(0, bw, 200):
            c.move_to(x + 0.5, 0); c.line_to(x + 0.5, bh)
        for y in range(0, bh, 200):
            c.move_to(0, y + 0.5); c.line_to(bw, y + 0.5)
        c.stroke()
    elif style == "pixelgrid":
        for y in range(0, bh, 30):
            for x in range(0, bw, 30):
                if (x // 30 + y // 30) % 2 == 0:
                    c.set_source_rgba(1, 1, 1, 0.025); c.rectangle(x, y, 30, 30); c.fill()
    elif style == "stripes":
        c.set_source_rgba(1, 1, 1, 0.18)
        for k in range(-bh, bw + bh, 90):
            c.move_to(k, 0); c.line_to(k + 45, 0); c.line_to(k + 45 - bh, bh); c.line_to(k - bh, bh); c.close_path()
        c.fill()
    elif style == "blobs":
        for _ in range(7):
            x, y = rng.uniform(0, bw), rng.uniform(0, bh)
            rg = cairo.RadialGradient(x, y, 0, x, y, rng.uniform(250, 520))
            col = hex2rgb(rng.choice(art["palette"]))
            rg.add_color_stop_rgba(0, *col, 0.28); rg.add_color_stop_rgba(1, *col, 0)
            c.set_source(rg); c.paint()
    elif style == "horizon":
        sy = 1250
        rg = cairo.RadialGradient(CX, sy, 0, CX, sy, 520)
        rg.add_color_stop_rgba(0, *acc, 0.55); rg.add_color_stop_rgba(1, *acc, 0)
        c.set_source(rg); c.paint()
        c.set_source_rgba(1, 1, 1, 0.12); c.set_line_width(2)
        for k in range(1, 16):
            y = sy + (k ** 1.7) * 6
            c.move_to(0, y); c.line_to(bw, y)
        for k in range(-12, 13):
            c.move_to(CX + k * 30, sy); c.line_to(CX + k * 260, bh)
        c.stroke()
    arr = np.ndarray((bh, bw, 4), np.uint8, s.get_data())
    if style in ("chalk", "paper"):
        nrng = np.random.default_rng(seed)
        noise = nrng.normal(0, 9 if style == "chalk" else 6, (bh, bw, 1)).astype(np.int16)
        noise = cv2.GaussianBlur(noise.astype(np.float32), (0, 0), 1.2)[..., None].astype(np.int16)
        a = arr[..., :3].astype(np.int16) + noise
        arr[..., :3] = np.clip(a, 0, 255).astype(np.uint8)
        if style == "chalk":
            for _ in range(10):  # faint eraser smudges
                x, y = rng.uniform(0, bw), rng.uniform(0, bh)
                rg = cairo.RadialGradient(x, y, 0, x, y, rng.uniform(80, 260))
                rg.add_color_stop_rgba(0, 1, 1, 1, 0.05); rg.add_color_stop_rgba(1, 1, 1, 1, 0)
                c.set_source(rg); c.paint()
    s.mark_dirty()
    return s


# ------------------------------------------------------------------ renderer
class Renderer:
    def __init__(self, level: dict, frames: list, events: list, art: dict, result: dict, seed: int):
        self.level, self.frames, self.events, self.art, self.result = level, frames, events, art, result
        self.seed = seed
        self.short = level.get("pace") == "short"
        self.first_frame = None
        self.rng = random.Random(seed)
        self.bg = make_background(art, seed)
        self.pal = [hex2rgb(c) for c in art["palette"]]
        self.text_rgb = hex2rgb(art["text"])
        self.accent = hex2rgb(art["accent"])
        self.outline = hex2rgb(art.get("text_outline") or ("#000000" if not art.get("ball_dark") else "#ffffff"))
        self.ball_cols = [hex2rgb(c) for c in art["ball_colors"]]
        self.glow = float(art.get("glow", 0))
        self.font = art.get("font", "DejaVu Sans")
        self.trails: dict[int, list] = {}
        self.particles: list = []
        self.waves: list = []
        self.confetti: list = []
        self.prev_broken = [False] * len(level["rings"])
        self.violations: list = []
        self.text_boxes = 0
        self.final_t = result["final_t"]
        self.total_s = result["total_s"]
        self.surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
        self.ctx = cairo.Context(self.surface)
        self.gsurf = cairo.ImageSurface(cairo.FORMAT_ARGB32, W // 4, H // 4)
        self.gctx = cairo.Context(self.gsurf)
        if art.get("crt"):
            yy = np.arange(H)[:, None]
            xx = np.arange(W)[None, :]
            vign = 1 - 0.45 * (((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2) / 2
            scan = np.where(yy % 4 < 2, 1.0, 0.78)
            self.crt_mask = np.clip(vign * scan, 0, 1).astype(np.float32)[..., None]
        self.ring_cols = [self.pal[i % len(self.pal)] for i in range(len(level["rings"]))]

    # ---------------------------------------------------------- text helpers
    def text(self, s: str, x: float, y: float, size: float, align: str = "center", rgb=None, alpha=1.0,
             bold=True, outline=True, glow=False, record=True):
        c = self.ctx
        c.select_font_face(self.font, cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL)
        c.set_font_size(size)
        ext = c.text_extents(s)
        if align == "center":
            tx = x - ext.width / 2 - ext.x_bearing
        elif align == "right":
            tx = x - ext.width - ext.x_bearing
        else:
            tx = x - ext.x_bearing
        ty = y
        # bounding box check (safe zones)
        x0, y0 = tx + ext.x_bearing, ty + ext.y_bearing
        x1, y1 = x0 + ext.width, y0 + ext.height
        if record:
            self.text_boxes += 1
            if x0 < 0 or y0 < 0 or x1 > SAFE_X or y1 > SAFE_Y:
                self.violations.append({"text": s, "box": [round(x0), round(y0), round(x1), round(y1)]})
        rgb = rgb or self.text_rgb
        if outline:
            c.move_to(tx, ty)
            c.text_path(s)
            c.set_source_rgba(*self.outline, 0.85 * alpha)
            c.set_line_width(max(3, size / 9))
            c.set_line_join(cairo.LINE_JOIN_ROUND)
            c.stroke()
        c.move_to(tx, ty)
        c.set_source_rgba(*rgb, alpha)
        c.show_text(s)
        if glow and self.glow >= 0.8:   # text halo only on dark neon-like themes (keeps text crisp)
            g = self.gctx
            g.select_font_face(self.font, cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
            g.set_font_size(size / 4)
            g.move_to(tx / 4, ty / 4)
            g.set_source_rgba(*rgb, 0.8 * alpha)
            g.show_text(s)
        return ext

    def fit_size(self, s: str, size: float, max_w: float) -> float:
        c = self.ctx
        c.select_font_face(self.font, cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
        c.set_font_size(size)
        w = c.text_extents(s).width
        return size if w <= max_w else size * max_w / w

    # ---------------------------------------------------------- shapes
    def stroke_arc(self, R, a0, a1, col, width, alpha=1.0, both=True):
        c = self.ctx
        style = self.art["stroke"]
        c.set_line_cap(cairo.LINE_CAP_ROUND if style in ("round", "tube", "glass", "candy", "pixel", "chalk", "brush") else cairo.LINE_CAP_BUTT)
        if style == "paper":
            c.new_sub_path(); c.arc(CX + 6, CY + 8, R, a0, a1)
            c.set_source_rgba(0, 0, 0, 0.25 * alpha); c.set_line_width(width); c.stroke()
        if style == "glass":
            c.new_sub_path(); c.arc(CX, CY, R, a0, a1)
            c.set_source_rgba(*col, 0.35 * alpha); c.set_line_width(width * 1.6); c.stroke()
            c.new_sub_path(); c.arc(CX, CY, R - width * 0.35, a0, a1)
            c.set_source_rgba(1, 1, 1, 0.75 * alpha); c.set_line_width(max(1.5, width * 0.18)); c.stroke()
        elif style == "tube":
            c.new_sub_path(); c.arc(CX, CY, R, a0, a1)
            c.set_source_rgba(*col, alpha); c.set_line_width(width); c.stroke()
            c.new_sub_path(); c.arc(CX, CY, R, a0, a1)
            c.set_source_rgba(*mix(col, (1, 1, 1), 0.65), alpha); c.set_line_width(max(1.5, width * 0.35)); c.stroke()
        elif style == "chalk":
            for k, (dr, a) in enumerate(((0, 0.75), (1.5, 0.35), (-1.5, 0.35))):
                c.new_sub_path(); c.arc(CX, CY, R + dr, a0, a1)
                c.set_source_rgba(*col, a * alpha); c.set_line_width(width * (0.8 if k else 1)); c.stroke()
        elif style == "candy":
            c.new_sub_path(); c.arc(CX, CY, R, a0, a1)
            c.set_source_rgba(*col, alpha); c.set_line_width(width); c.stroke()
            c.set_dash([width * 0.8, width * 0.8], 0)
            c.new_sub_path(); c.arc(CX, CY, R, a0, a1)
            c.set_source_rgba(1, 1, 1, 0.55 * alpha); c.set_line_width(width * 0.7); c.stroke()
            c.set_dash([], 0)
        elif style == "line":
            c.new_sub_path(); c.arc(CX, CY, R, a0, a1)
            c.set_source_rgba(*col, alpha); c.set_line_width(max(2.5, width * 0.45)); c.stroke()
        elif style == "brush":
            c.new_sub_path(); c.arc(CX, CY, R, a0, a1)
            c.set_source_rgba(*col, 0.9 * alpha); c.set_line_width(width); c.stroke()
            c.new_sub_path(); c.arc(CX, CY, R + width * 0.3, a0 + 0.05, a1)
            c.set_source_rgba(*col, 0.35 * alpha); c.set_line_width(width * 0.4); c.stroke()
        else:
            c.new_sub_path(); c.arc(CX, CY, R, a0, a1)
            c.set_source_rgba(*col, alpha); c.set_line_width(width); c.stroke()
        if self.glow > 0 and both:
            g = self.gctx
            g.set_line_cap(cairo.LINE_CAP_ROUND)
            g.new_sub_path(); g.arc(CX / 4, CY / 4, R / 4, a0, a1)
            g.set_source_rgba(*col, alpha); g.set_line_width(max(1.0, width / 4 * 1.6)); g.stroke()

    def stroke_poly(self, R, angle, sides, col, width):
        """Regular polygon ring (circumradius R) drawn in the theme's stroke style."""
        c = self.ctx
        style = self.art["stroke"]

        def path(ctx, r, cx, cy, dx=0.0, dy=0.0):
            ctx.new_path()
            for j in range(sides):
                a = angle + j * TAU / sides
                ctx.line_to(cx + dx + r * math.cos(a), cy + dy + r * math.sin(a))
            ctx.close_path()

        c.set_line_join(cairo.LINE_JOIN_ROUND)
        if style == "paper":
            path(c, R, CX, CY, 6, 8); c.set_source_rgba(0, 0, 0, 0.25); c.set_line_width(width); c.stroke()
        if style == "chalk":
            for k, (dr, a) in enumerate(((0, 0.75), (1.5, 0.35), (-1.5, 0.35))):
                path(c, R + dr, CX, CY); c.set_source_rgba(*col, a); c.set_line_width(width * (0.8 if k else 1)); c.stroke()
        else:
            if style == "glass":
                path(c, R, CX, CY); c.set_source_rgba(*col, 0.35); c.set_line_width(width * 1.6); c.stroke()
            path(c, R, CX, CY)
            c.set_source_rgba(*col, 0.9 if style == "brush" else 1.0)
            c.set_line_width(max(2.5, width * 0.45) if style == "line" else width); c.stroke()
            if style in ("tube", "glass"):
                path(c, R, CX, CY)
                c.set_source_rgba(*(mix(col, (1, 1, 1), 0.65) if style == "tube" else (1, 1, 1)), 0.75)
                c.set_line_width(max(1.5, width * (0.35 if style == "tube" else 0.18))); c.stroke()
            elif style == "candy":
                c.set_dash([width * 0.8, width * 0.8], 0)
                path(c, R, CX, CY); c.set_source_rgba(1, 1, 1, 0.55); c.set_line_width(width * 0.7); c.stroke()
                c.set_dash([], 0)
        if self.glow > 0:
            g = self.gctx
            g.set_line_join(cairo.LINE_JOIN_ROUND)
            path(g, R / 4, CX / 4, CY / 4)
            g.set_source_rgba(*col, 1.0); g.set_line_width(max(1.0, width / 4 * 1.6)); g.stroke()

    def draw_ring(self, i, st, t):
        angle, broken, hp_left, gap_open, walls, r_now = st
        if broken:
            return
        ring = self.level["rings"][i]
        col = self.ring_cols[i]
        width = ring["thickness"]
        gaps = sorted(((angle + c) % TAU, w) for c, w in ring["gaps"])
        if ring.get("sides"):
            self.stroke_poly(r_now, angle, ring["sides"], col, width)
        elif not gaps:
            self.stroke_arc(r_now, 0, TAU, col, width)
        else:
            for k, (gc, gw) in enumerate(gaps):
                nc, nw = gaps[(k + 1) % len(gaps)]
                a0 = gc + gw / 2
                a1 = nc - nw / 2
                if a1 <= a0:
                    a1 += TAU
                self.stroke_arc(r_now, a0, a1, col, width)
            if not gap_open:   # blink: the door is shut, show it as a dimmer bar
                for gc, gw in gaps:
                    self.stroke_arc(r_now, gc - gw / 2, gc + gw / 2, mix(col, self.accent, 0.5), width * 0.7, alpha=0.8)
            for wc, ww in walls:
                a = angle + wc
                self.stroke_arc(r_now, a - ww / 2, a + ww / 2, self.accent, width * 1.15)
        if hp_left is not None and ring.get("hp"):
            x, y = CX, CY - r_now - width / 2 - 6
            if y > 70:
                self.text(f"{max(0, hp_left):,}", x, y, 30 if not ring.get("label") == "BOSS" else 40, rgb=col)

    def draw_crowd(self, fr):
        """Thousands of balls: one path per colour, no trails."""
        c = self.ctx
        r = self.level["balls"]["radius"]
        xy, col = fr["crowd"]
        dark = self.art.get("ball_dark")
        for k in range(len(self.ball_cols)):
            pts = xy[col == k]
            if not len(pts):
                continue
            rgb = self.ball_cols[k]
            c.new_path()
            for x, y in pts:
                c.new_sub_path(); c.arc(CX + x, CY + y, r, 0, TAU)
            c.set_source_rgb(*rgb); c.fill_preserve()
            c.set_source_rgba(*((1, 1, 1) if dark else (0, 0, 0)), 0.28); c.set_line_width(1.2); c.stroke()
            c.new_path()
            for x, y in pts:
                c.new_sub_path(); c.arc(CX + x - r * 0.3, CY + y - r * 0.3, r * 0.32, 0, TAU)
            c.set_source_rgba(1, 1, 1, 0.5); c.fill()
            if self.glow > 0:
                g = self.gctx
                g.new_path()
                for x, y in pts:
                    g.new_sub_path(); g.arc((CX + x) / 4, (CY + y) / 4, r / 4 * 1.5, 0, TAU)
                g.set_source_rgba(*rgb, 0.7); g.fill()

    def draw_gear(self, x, y, gr, ang):
        """A chunky gear in the theme's accent colour (solid: balls bounce off it)."""
        c = self.ctx
        teeth = max(8, int(gr / 5))
        col = (0.86, 0.66, 0.26)       # brass reads on every background
        dark = (0.36, 0.24, 0.07)
        c.save(); c.translate(CX + x, CY + y); c.rotate(ang)
        c.new_path()
        tw = TAU / teeth
        for k in range(teeth):
            a = k * tw
            for da, rr in ((-0.30, 0.86), (-0.18, 1.0), (0.18, 1.0), (0.30, 0.86)):
                c.line_to(gr * rr * math.cos(a + da * tw), gr * rr * math.sin(a + da * tw))
        c.close_path()
        c.set_source_rgb(*col); c.fill_preserve()
        c.set_source_rgba(*dark, 0.9); c.set_line_width(2.5); c.stroke()
        c.arc(0, 0, gr * 0.62, 0, TAU); c.set_source_rgba(*dark, 0.35); c.fill()
        for k in range(5):   # spokes show the spin
            a = k * TAU / 5
            c.move_to(gr * 0.16 * math.cos(a), gr * 0.16 * math.sin(a))
            c.line_to(gr * 0.58 * math.cos(a), gr * 0.58 * math.sin(a))
        c.set_source_rgb(*col); c.set_line_width(gr * 0.12); c.stroke()
        c.arc(0, 0, gr * 0.2, 0, TAU); c.set_source_rgb(*col); c.fill()
        c.arc(0, 0, gr * 0.08, 0, TAU); c.set_source_rgb(*dark); c.fill()
        c.restore()
        if self.glow > 0:
            g = self.gctx
            g.arc((CX + x) / 4, (CY + y) / 4, gr / 4 * 1.1, 0, TAU)
            g.set_source_rgba(*col, 0.45); g.fill()

    def draw_saws(self, fr, t):
        c = self.ctx
        armed = t >= self.level.get("saw_start", 4.0)
        metal = (0.62, 0.65, 0.71)
        for (x, y, sr, spin, gear, _) in fr.get("saws", []):
            if gear:
                self.draw_gear(x, y, sr, spin)
                continue
            c.save(); c.translate(CX + x, CY + y); c.rotate(spin)
            teeth = 14
            c.new_path()
            for k in range(teeth * 2):
                a = k * math.pi / teeth
                rr = sr if k % 2 == 0 else sr * 0.78
                c.line_to(rr * math.cos(a), rr * math.sin(a))
            c.close_path()
            c.set_source_rgba(*metal, 1.0 if armed else 0.45); c.fill_preserve()
            c.set_source_rgba(0.12, 0.12, 0.15, 0.95); c.set_line_width(3); c.stroke()
            c.arc(0, 0, sr * 0.42, 0, TAU); c.set_source_rgba(0.9, 0.15, 0.12, 0.95 if armed else 0.4); c.fill()
            c.arc(0, 0, sr * 0.14, 0, TAU); c.set_source_rgb(0.1, 0.1, 0.12); c.fill()
            c.restore()
            if self.glow > 0 and armed:
                g = self.gctx
                g.arc((CX + x) / 4, (CY + y) / 4, sr / 4 * 1.3, 0, TAU)
                g.set_source_rgba(1.0, 0.25, 0.2, 0.5); g.fill()

    def draw_balls(self, fr):
        if "crowd" in fr:
            return self.draw_crowd(fr)
        c = self.ctx
        r = self.level["balls"]["radius"]
        alive = set()
        for (x, y, color, bid) in fr["balls"]:
            alive.add(bid)
            tr = self.trails.setdefault(bid, [])
            tr.append((x, y))
            if len(tr) > 9:
                tr.pop(0)
            col = self.ball_cols[color % len(self.ball_cols)]
            c.set_line_cap(cairo.LINE_CAP_ROUND)
            for k in range(1, len(tr)):
                f = k / len(tr)
                c.move_to(CX + tr[k - 1][0], CY + tr[k - 1][1])
                c.line_to(CX + tr[k][0], CY + tr[k][1])
                c.set_source_rgba(*col, 0.5 * f)
                c.set_line_width(2 * r * (0.25 + 0.6 * f))
                c.stroke()
            c.arc(CX + x, CY + y, r, 0, TAU)
            c.set_source_rgb(*col); c.fill_preserve()
            c.set_source_rgba(*(0, 0, 0) if not self.art.get("ball_dark") else (1, 1, 1), 0.35)
            c.set_line_width(2); c.stroke()
            c.arc(CX + x - r * 0.3, CY + y - r * 0.3, r * 0.3, 0, TAU)
            c.set_source_rgba(1, 1, 1, 0.55); c.fill()
            if self.glow > 0:
                g = self.gctx
                g.arc((CX + x) / 4, (CY + y) / 4, r / 4 * 1.6, 0, TAU)
                g.set_source_rgba(*col, 0.9); g.fill()
        for bid in list(self.trails):
            if bid not in alive:
                del self.trails[bid]

    def spawn_shatter(self, i, st):
        ring = self.level["rings"][i]
        R = st[5]
        rng = random.Random(self.seed * 31 + i)
        col = self.ring_cols[i]
        for k in range(36):
            a = rng.uniform(0, TAU)
            sp = rng.uniform(120, 520)
            self.particles.append([CX + R * math.cos(a), CY + R * math.sin(a), sp * math.cos(a), sp * math.sin(a) - 120,
                                   rng.uniform(0.7, 1.3), col, rng.uniform(4, 9), rng.uniform(0, TAU)])
        self.waves.append([R, col, 0.0])

    def step_fx(self, dt):
        c = self.ctx
        keep = []
        for p in self.particles:
            p[0] += p[2] * dt; p[1] += p[3] * dt; p[3] += 900 * dt; p[4] -= dt; p[7] += 6 * dt
            if p[4] > 0:
                c.save(); c.translate(p[0], p[1]); c.rotate(p[7])
                c.rectangle(-p[6], -p[6] / 2.5, 2 * p[6], 2 * p[6] / 2.5)
                c.set_source_rgba(*p[5], min(1, p[4])); c.fill(); c.restore()
                keep.append(p)
        self.particles = keep
        keepw = []
        for w in self.waves:
            w[2] += dt
            if w[2] < 0.5:
                c.new_sub_path(); c.arc(CX, CY, w[0] + 260 * w[2], 0, TAU)
                c.set_source_rgba(*w[1], 0.5 * (1 - w[2] / 0.5)); c.set_line_width(6); c.stroke()
                keepw.append(w)
        self.waves = keepw

    def draw_arena(self):
        a = self.level["arena"]
        c = self.ctx
        c.set_source_rgba(*self.accent, 0.25)
        c.set_line_width(3)
        if a["shape"] == "circle":
            c.new_sub_path(); c.arc(CX, CY, a["size"], 0, TAU)
        else:
            s = a["size"]
            c.rectangle(CX - s, CY - s, 2 * s, 2 * s)
        c.stroke()

    # ---------------------------------------------------------- HUD
    def hud(self, fr, t):
        art = self.art
        n = len(self.level["rings"])
        hook = art["hook"]
        # hook: big for the first 3.5 s, then compact (stays on screen for sound-off viewers)
        k = min(1.0, max(0.0, (t - 3.0) / 0.5))
        size0, size1 = 74, 50
        size = size0 + (size1 - size0) * k
        y = 150 - 40 * k
        for j, line in enumerate(hook):
            sz = self.fit_size(line, size, BAND_W - 2 * MARGIN)
            self.text(line, CX, y + j * (sz * 1.18), sz, glow=True)
        y_info = 262   # fixed info row, below the hook, above the arena
        fmt = self.level["format"]
        if fmt == "countdown":
            timer = self.level["timer_s"]
            left = max(0.0, timer - t) if t < self.final_t else max(0.0, timer - self.final_t)
            col = self.accent if left > 10 else (1.0, 0.35, 0.3)
            self.text(f"{left:05.2f}", CX, y_info + 72, 84, rgb=col, glow=True)
        elif fmt == "named_stages":
            cur = next((r for r, st in zip(self.level["rings"], fr["rings"]) if not st[1]), None)
            if cur and t < self.final_t:
                self.text(cur["label"], CX, y_info + 46, self.fit_size(cur["label"], 46, BAND_W - 2 * MARGIN), rgb=self.accent)
        elif fmt == "gravity_flip" and t < self.final_t:
            gx, gy = fr["g"]
            self.arrow(CX, y_info + 40, math.atan2(gy, gx))
            self.text("GRAVITY", CX - 70, y_info + 54, 34, align="right")
        elif fmt in ("race", "guess_winner"):
            self.legend(y_info + 30)
        elif fmt == "boss_ring":
            boss = self.level["rings"][-1]
            hp = fr["rings"][-1][2]
            if hp is not None and t < self.final_t + 0.5:
                frac = max(0, hp) / boss["hp"]
                x0, x1, yy = BAND_L + 60, BAND_R - 60, y_info + 30
                c = self.ctx
                c.set_source_rgba(0, 0, 0, 0.35); c.rectangle(x0, yy, x1 - x0, 26); c.fill()
                c.set_source_rgb(*self.ring_cols[-1]); c.rectangle(x0, yy, (x1 - x0) * frac, 26); c.fill()
                self.text(f"BOSS HP {max(0, hp)}", CX, yy - 10, 32)
        # bottom counters (above the 80 % line)
        esc = fr["escaped"]
        left = n - esc
        yb = 1405
        col_w = (BAND_W - 2 * MARGIN) / 3
        labels = [("RINGS LEFT" if self.level.get("break_on_cross", True) else "RINGS PASSED", f"{left if self.level.get('break_on_cross', True) else esc}/{n}"),
                  ("BOUNCES", f"{(fr['bounces'] if t <= self.final_t else self.result['bounces']):,}"), ("TIME", f"{min(t, self.final_t):.1f}s")]
        # ball counter whenever the number of balls can change (crowd, chain reaction, splits)
        count = fr["count"] if "count" in fr else len(fr["balls"])
        killed = fr.get("killed", 0)
        if t > self.final_t:   # freeze at the moment the last ring broke, like the outro says
            count = self.result.get("balls_end", count)
            killed = self.result.get("killed", killed)
        if self.level.get("crowd") or self.level.get("spawn_on_escape") or self.level.get("split_on_escape"):
            labels[1] = ("BALLS", f"{count:,}")
            if any(s.get("kind", "saw") == "saw" for s in self.level.get("saws", [])):
                labels[2] = ("SAWED", f"{killed:,}")
        if count != getattr(self, "_last_count", count):
            self._count_pop = t
        self._last_count = count
        for j, (lab, val) in enumerate(labels):
            x = BAND_L + MARGIN + col_w * (j + 0.5)
            self.text(lab, x, yb, 28, alpha=0.85)
            pop = 1.0
            if lab == "BALLS":
                pop = 1 + 0.18 * max(0.0, 1 - (t - getattr(self, "_count_pop", -9)) / 0.25)
            self.text(val, x, yb + 64, self.fit_size(val, 58 * pop, col_w - 8), glow=True)
        if fmt == "guess_winner" and t < 3.5:
            a = 1.0 if t < 3.0 else (3.5 - t) / 0.5
            c = self.ctx
            c.set_source_rgba(0, 0, 0, 0.45 * a); c.rectangle(0, 560, W, 300); c.fill()
            self.text("PICK A COLOR NOW!", CX, 680, 62, alpha=a, rgb=self.accent)
            self.text(f"{max(1, 3 - int(t))}", CX, 800, 96, alpha=a)

    def legend(self, y):
        """Dot + name per ball, measured so names never overlap; shrinks to fit the safe band."""
        names = self.art["ball_names"]
        nb = self.level["balls"]["count"]
        c = self.ctx
        span = BAND_W - 2 * MARGIN
        dot, pad, gap = 14, 10, 34
        for size in (36, 32, 28, 24, 21, 18):
            c.select_font_face(self.font, cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
            c.set_font_size(size)
            widths = [c.text_extents(names[j]).x_advance for j in range(nb)]
            total = sum(widths) + nb * (2 * dot + pad) + (nb - 1) * gap
            if total <= span:
                break
        x = BAND_L + MARGIN + (span - total) / 2
        for j in range(nb):
            c.arc(x + dot, y, dot, 0, TAU); c.set_source_rgb(*self.ball_cols[j]); c.fill()
            x += 2 * dot + pad
            self.text(names[j], x, y + size * 0.38, size, align="left", rgb=self.ball_cols[j])
            x += widths[j] + gap

    def arrow(self, x, y, ang):
        c = self.ctx
        c.save(); c.translate(x, y); c.rotate(ang)
        c.move_to(-34, 0); c.line_to(22, 0)
        c.set_source_rgb(*self.accent); c.set_line_width(8); c.stroke()
        c.move_to(36, 0); c.line_to(14, -16); c.line_to(14, 16); c.close_path(); c.fill()
        c.restore()

    def outro_short(self, t):
        """Quick result card over the still-moving scene; no goodbye, the clip loops."""
        dt = t - self.final_t - 0.1
        if dt < 0:
            return
        a = min(1.0, dt / 0.15)
        c = self.ctx
        c.set_source_rgba(0, 0, 0, 0.45 * a); c.rectangle(0, 620, W, 330); c.fill()
        o = self.art["outro"]
        sz = self.fit_size(o["title"], 120, (BAND_W - 2 * MARGIN) / 1.26) * (1 + 0.25 * max(0.0, 1 - dt / 0.2))
        self.text(o["title"], CX, 780, sz, rgb=(1, 1, 1), alpha=a, glow=True)
        if o["lines"]:
            self.text(o["lines"][0], CX, 885, self.fit_size(o["lines"][0], 56, BAND_W - 2 * MARGIN), rgb=(1, 1, 1), alpha=a)

    def outro(self, t):
        if self.short:
            return self.outro_short(t)
        dt = t - self.final_t - 0.35
        if dt < 0:
            return
        a = min(1.0, dt / 0.4)
        c = self.ctx
        c.set_source_rgba(0, 0, 0, (0.72 if self.level.get("crowd") else 0.5) * a)   # crowds are busy: darker
        c.rectangle(0, 0, W, H); c.fill()
        # confetti (behind the text)
        if not self.confetti:
            rng = random.Random(self.seed + 99)
            for _ in range(140):
                self.confetti.append([rng.uniform(40, W - 40), rng.uniform(-400, 0), rng.uniform(-60, 60),
                                      rng.uniform(150, 420), self.pal[rng.randrange(len(self.pal))], rng.uniform(0, TAU),
                                      rng.uniform(-6, 6)])
        for p in self.confetti:
            p[0] += p[2] / FPS; p[1] += p[3] / FPS; p[5] += p[6] / FPS
            if p[1] > SAFE_Y - 10:
                p[1] = -20
            c.save(); c.translate(p[0], p[1]); c.rotate(p[5])
            c.rectangle(-7, -3.5, 14, 7); c.set_source_rgba(*p[4], 0.9); c.fill(); c.restore()

        o = self.art["outro"]
        pop = 1 + 0.25 * max(0.0, 1 - dt / 0.25)
        sz = self.fit_size(o["title"], 120, (BAND_W - 2 * MARGIN) / 1.26) * pop
        self.text(o["title"], CX, 700, sz, rgb=self.accent, alpha=a, glow=True)
        for j, line in enumerate(o["lines"]):
            la = min(1.0, max(0.0, (dt - 0.4 - 0.25 * j) / 0.3))
            self.text(line, CX, 840 + j * 78, self.fit_size(line, 56, BAND_W - 2 * MARGIN), alpha=la)
        ca = min(1.0, max(0.0, (dt - 1.4) / 0.4))
        self.text(o["cta"], CX, 1180, self.fit_size(o["cta"], 64, BAND_W - 2 * MARGIN), rgb=self.accent, alpha=ca, glow=True)
    # ---------------------------------------------------------- frame
    def draw_frame(self, fi: int) -> cairo.ImageSurface:
        fr = self.frames[fi]
        t = fi / FPS
        c = self.ctx
        style = self.art["bg_style"]
        if style in ("stars", "stripes"):
            off = (t * (25 if style == "stars" else 40)) % 400
            c.set_source_surface(self.bg, 0, -400 + off)
        else:
            c.set_source_surface(self.bg, 0, 0)
        c.paint()
        if self.glow > 0:
            g = self.gctx
            g.set_operator(cairo.OPERATOR_CLEAR); g.paint(); g.set_operator(cairo.OPERATOR_OVER)
        k = CROWD_SCALE if self.level.get("crowd") or self.short else ARENA_SCALE
        c.save(); c.translate(CX * (1 - k), CY * (1 - k)); c.scale(k, k)
        if self.art.get("pixelate"):
            c.set_antialias(cairo.ANTIALIAS_NONE)
        if self.glow > 0:
            g = self.gctx
            g.save(); g.translate(CX / 4 * (1 - k), CY / 4 * (1 - k)); g.scale(k, k)
        self.draw_arena()
        for i, st in enumerate(fr["rings"]):
            if st[1] and not self.prev_broken[i]:
                self.spawn_shatter(i, st)
            self.prev_broken[i] = st[1]
            self.draw_ring(i, st, t)
        self.step_fx(1 / FPS)
        self.draw_balls(fr)
        if fr.get("saws"):
            self.draw_saws(fr, t)
        c.restore()
        if self.glow > 0:
            self.gctx.restore()
        self.surface.flush()
        arr = np.ndarray((H, W, 4), np.uint8, self.surface.get_data())
        if self.art.get("pixelate"):
            p = self.art["pixelate"]
            small = cv2.resize(arr, (W // p, H // p), interpolation=cv2.INTER_NEAREST)
            arr[:] = cv2.resize(small, (W, H), interpolation=cv2.INTER_NEAREST)
        self.surface.mark_dirty()
        self.hud(fr, t)
        self.outro(t)
        self.surface.flush()
        arr = np.ndarray((H, W, 4), np.uint8, self.surface.get_data())
        if self.glow > 0:
            self.gsurf.flush()
            garr = np.ndarray((H // 4, W // 4, 4), np.uint8, self.gsurf.get_data())
            blur = cv2.GaussianBlur(garr, (0, 0), 6)
            blur2 = cv2.GaussianBlur(garr, (0, 0), 2)
            glow = cv2.addWeighted(blur, 1.4, blur2, 0.6, 0)
            up = cv2.resize(glow, (W, H), interpolation=cv2.INTER_LINEAR)
            cv2.addWeighted(arr, 1.0, up, self.glow, 0, dst=arr)
        if self.art.get("crt"):
            arr[..., :3] = (arr[..., :3] * self.crt_mask).astype(np.uint8)
        arr[..., 3] = 255
        if self.short:      # dissolve into the first frame so the loop has no visible cut
            if fi == 0:
                self.first_frame = arr.copy()
            left = len(self.frames) - 1 - fi
            if left < 9 and self.first_frame is not None:
                w = 1 - left / 9
                cv2.addWeighted(arr, 1 - w, self.first_frame, w, 0, dst=arr)
        self.surface.mark_dirty()
        return self.surface


def render_video(renderer: Renderer, audio_wav: Path, out_mp4: Path, crf: int = 17, preset: str = "medium") -> dict:
    n = len(renderer.frames)
    cmd = ["ffmpeg", "-y", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "bgra", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
           "-i", str(audio_wav),
           "-map", "0:v", "-map", "1:a",
           "-c:v", "libx264", "-preset", preset, "-tune", "animation", "-crf", str(crf), "-pix_fmt", "yuv420p", "-profile:v", "high",
           "-r", str(FPS), "-g", str(FPS * 2),
           "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
           "-movflags", "+faststart", "-t", f"{n / FPS:.3f}", str(out_mp4)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        for fi in range(n):
            s = renderer.draw_frame(fi)
            proc.stdin.write(bytes(s.get_data()))
    finally:
        proc.stdin.close()
        rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed with code {rc}")
    return {"frames": n, "text_boxes": renderer.text_boxes, "safe_zone_violations": renderer.violations[:20],
            "violation_count": len(renderer.violations)}
