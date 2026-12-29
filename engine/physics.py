"""Deterministic 2D ball-escape physics.

Fixed timestep (FPS * SUBSTEPS Hz). The same level spec + seed always gives the
same result, bit for bit, on the same Python build. The renderer only replays
what this simulation recorded: the outcome is never edited.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

FPS = 30
SUBSTEPS = 12          # >= 10 substeps per frame (spec)
DT = 1.0 / (FPS * SUBSTEPS)
TAU = 2 * math.pi
MAX_BALLS = 10


def wrap(a: float) -> float:
    """Wrap angle to [-pi, pi)."""
    return (a + math.pi) % TAU - math.pi


# ---------------------------------------------------------------- rotation laws
def law_angle(law: dict, t: float) -> float:
    typ = law.get("type", "constant")
    s = law.get("speed", 0.0) * law.get("dir", 1)
    ph = law.get("phase", 0.0)
    if typ == "constant":
        return ph + s * t
    if typ == "swing":
        return ph + law.get("amp", 1.0) * math.sin(law.get("freq", 1.0) * t + law.get("swing_phase", 0.0))
    if typ == "reverse":
        n = law.get("period", 3.0)
        k = int(t // n)
        r = t - k * n
        return ph + s * (r if k % 2 == 0 else n - r)
    if typ == "accel":
        a = law.get("accel", 0.02) * law.get("dir", 1)
        return ph + s * t + 0.5 * a * t * t
    raise ValueError(f"unknown rotation law {typ}")


@dataclass
class Ring:
    idx: int
    radius: float
    thickness: float
    gaps: list            # [(center, width)] radians, relative to ring angle
    law: dict
    restitution: float = 1.0
    sticky: bool = False
    hp: int | None = None
    blink: dict | None = None   # {period, duty, phase}
    walls: list = field(default_factory=list)  # [{gap, width, amp, freq, phase}]
    gravity: tuple | None = None
    label: str = ""
    mechanic: str = ""
    shrink: float = 0.0          # fraction per second
    shrink_min: float = 1.0
    # runtime
    broken: bool = False
    broken_t: float | None = None
    crossed_t: float | None = None
    hp_left: int | None = None
    angle: float = 0.0
    omega: float = 0.0
    r_now: float = 0.0
    gap_open: bool = True
    wall_centers: list = field(default_factory=list)

    def update(self, t: float):
        self.angle = law_angle(self.law, t)
        h = 1e-4
        self.omega = (law_angle(self.law, t + h) - law_angle(self.law, t - h)) / (2 * h)
        if self.shrink:
            self.r_now = self.radius * max(self.shrink_min, 1.0 - self.shrink * t)
        else:
            self.r_now = self.radius
        if self.blink:
            p = self.blink["period"]
            ph = ((t + self.blink.get("phase", 0.0)) % p) / p
            self.gap_open = ph < self.blink.get("duty", 0.5)
        else:
            self.gap_open = True
        self.wall_centers = [
            (w["gap"], self.gaps[w["gap"]][0] + w["amp"] * math.sin(w["freq"] * t + w.get("phase", 0.0)), w["width"])
            for w in self.walls
        ]

    def solid_edges(self):
        """Angles (absolute) of the ends of solid arcs, for end-cap collisions."""
        if not self.gap_open:
            return []
        edges = []
        for c, w in self.gaps:
            edges.append(self.angle + c - w / 2)
            edges.append(self.angle + c + w / 2)
        for _, wc, ww in self.wall_centers:
            edges.append(self.angle + wc - ww / 2)
            edges.append(self.angle + wc + ww / 2)
        return edges

    def is_open_at(self, phi: float) -> bool:
        if not self.gap_open or not self.gaps:
            return False
        rel = phi - self.angle
        inside = False
        for c, w in self.gaps:
            if abs(wrap(rel - c)) < w / 2:
                inside = True
                break
        if not inside:
            return False
        for _, wc, ww in self.wall_centers:
            if abs(wrap(rel - wc)) < ww / 2:
                return False
        return True


@dataclass
class Ball:
    bid: int
    x: float
    y: float
    vx: float
    vy: float
    r: float
    color: int
    side: dict = field(default_factory=dict)   # ring idx -> -1 inside / +1 outside
    out_t: float | None = None                  # left the outermost ring
    last_hit: dict = field(default_factory=dict)


class Sim:
    """Run a level. Call run(max_t, record=...)."""
    substeps = SUBSTEPS

    def __init__(self, level: dict, seed: int):
        self.level = level
        self.seed = seed
        self.rng = random.Random(seed)
        self.fmt = level["format"]
        self.break_on_cross = level.get("break_on_cross", True)
        self.spawn_on_escape = level.get("spawn_on_escape", False)
        self.split_on_escape = level.get("split_on_escape", False)
        self.ball_collide = level["balls"]["count"] > 1 or self.spawn_on_escape or self.split_on_escape
        self.base_g = tuple(level.get("gravity", (0.0, 0.0)))
        self.flip_period = level.get("gravity_flip_period")
        self.vmin = level.get("vmin", 380.0)
        self.friction = level.get("friction", 0.12)
        self.vmax = level.get("vmax", 1100.0)
        self.arena = level.get("arena", {"shape": "circle", "size": 520})
        g_off = self.rng.uniform(0, TAU)
        self.rings: list[Ring] = []
        for i, rs in enumerate(level["rings"]):
            law = dict(rs["law"])
            jitter = 0.0 if level.get("spiral") else self.rng.uniform(-0.6, 0.6)
            law["phase"] = law.get("phase", 0.0) + g_off + jitter
            ring = Ring(
                idx=i, radius=rs["radius"], thickness=rs["thickness"],
                gaps=[tuple(g) for g in rs["gaps"]], law=law,
                restitution=rs.get("restitution", 1.0), sticky=rs.get("sticky", False),
                hp=rs.get("hp"), blink=rs.get("blink"), walls=rs.get("walls", []),
                gravity=tuple(rs["gravity"]) if rs.get("gravity") else None,
                label=rs.get("label", ""), mechanic=rs.get("mechanic", ""),
                shrink=rs.get("shrink", 0.0), shrink_min=rs.get("shrink_min", 1.0),
            )
            ring.hp_left = ring.hp
            ring.update(0.0)
            self.rings.append(ring)
        self.balls: list[Ball] = []
        self.next_bid = 0
        bcfg = level["balls"]
        n = bcfg["count"]
        spd = self.rng.uniform(0.55, 0.85) * self.vmax
        for b in range(n):
            if n == 1:
                a0 = self.rng.uniform(0, TAU)
                rr = self.rng.uniform(0.15, 0.45) * self.rings[0].radius
                x, y = rr * math.cos(a0), rr * math.sin(a0)
            else:
                a0 = TAU * b / n + self.rng.uniform(-0.2, 0.2)
                x, y = 0.3 * self.rings[0].radius * math.cos(a0), 0.3 * self.rings[0].radius * math.sin(a0)
            a = self.rng.uniform(0, TAU)
            self.balls.append(self._new_ball(x, y, spd * math.cos(a), spd * math.sin(a), bcfg["radius"], b))
        self.t = 0.0
        self.events: list[dict] = []      # ring escapes (pacing events)
        self.bounces: list[tuple] = []    # (t, ball color, ring idx or -1)
        self.n_bounces = 0
        self.winner: int | None = None
        self.final_t: float | None = None
        self.frames: list[dict] = []

    def _new_ball(self, x, y, vx, vy, r, color):
        b = Ball(self.next_bid, x, y, vx, vy, r, color)
        self.next_bid += 1
        for ring in self.rings:
            b.side[ring.idx] = -1 if math.hypot(x, y) < ring.r_now else 1
        return b

    # ------------------------------------------------------------ physics
    def gravity(self):
        g = self.base_g
        for ring in self.rings:
            if not ring.broken and ring.gravity is not None:
                g = ring.gravity
                break
        if self.flip_period:
            k = int(self.t // self.flip_period)
            if k % 2 == 1:
                g = (-g[0], -g[1])
        return g

    def _bounce(self, ball: Ball, ring_idx: int):
        self.n_bounces += 1
        last = ball.last_hit.get(ring_idx, -1.0)
        if self.t - last > 0.06:
            self.bounces.append((round(self.t, 4), ball.color, ring_idx))
        ball.last_hit[ring_idx] = self.t

    def _escape(self, ring: Ring, ball: Ball | None, how: str):
        if ring.crossed_t is not None:
            return
        ring.crossed_t = self.t
        self.events.append({"t": round(self.t, 4), "ring": ring.idx, "ball": None if ball is None else ball.color, "how": how})
        if self.break_on_cross or how == "hp":
            ring.broken = True
            ring.broken_t = self.t
        if ball is not None and self.spawn_on_escape and len(self.balls) < MAX_BALLS:
            a = self.rng.uniform(0, TAU)
            s = math.hypot(ball.vx, ball.vy)
            nb = self._new_ball(0.0, 0.0, s * math.cos(a), s * math.sin(a), ball.r, len(self.balls))
            self.balls.append(nb)
        if ball is not None and self.split_on_escape and len(self.balls) < MAX_BALLS:
            ang = math.atan2(ball.vy, ball.vx) + 0.5
            s = math.hypot(ball.vx, ball.vy)
            # colour change on every split: both halves move to the next colour
            ball.color = (ball.color + 1) % 6
            nb = self._new_ball(ball.x, ball.y, s * math.cos(ang), s * math.sin(ang), ball.r, ball.color)
            nb.side = dict(ball.side)
            self.balls.append(nb)
        if ring.idx == len(self.rings) - 1:
            self.final_t = self.t
            if ball is not None:
                self.winner = ball.color

    def _hit_ring(self, ball: Ball, ring: Ring, nx: float, ny: float):
        """Reflect ball off a ring surface with outward normal (nx, ny) pointing toward the ball."""
        vn = ball.vx * nx + ball.vy * ny
        if vn >= 0:
            return False
        e = ring.restitution
        ball.vx -= (1 + e) * vn * nx
        ball.vy -= (1 + e) * vn * ny
        # surface friction: the moving ring drags the ball tangentially (sticky rings drag hard)
        fric = 0.45 if ring.sticky else self.friction
        tx, ty = -ny, nx
        vt = ball.vx * tx + ball.vy * ty
        # surface velocity at contact point = omega x r ; tangent (-ny, nx) is CCW when n points outward
        outward = (nx * ball.x + ny * ball.y) > 0
        surf = ring.omega * ring.r_now * (1 if outward else -1)
        dv = fric * (surf - vt)
        ball.vx += dv * tx
        ball.vy += dv * ty
        self._bounce(ball, ring.idx)
        if ring.hp_left is not None:
            ring.hp_left -= 1
            if ring.hp_left <= 0:
                self._escape(ring, ball, "hp")
        return True

    def step(self):
        t = self.t
        for ring in self.rings:
            if not ring.broken:
                ring.update(t)
        gx, gy = self.gravity()
        for ball in self.balls:
            ball.vx += gx * DT
            ball.vy += gy * DT
            ball.x += ball.vx * DT
            ball.y += ball.vy * DT
            d = math.hypot(ball.x, ball.y) or 1e-9
            nx, ny = ball.x / d, ball.y / d
            phi = math.atan2(ball.y, ball.x)
            for ring in self.rings:
                if ring.broken:
                    continue
                R, h, r = ring.r_now, ring.thickness / 2, ball.r
                side = ball.side[ring.idx]
                if abs(d - R) > r + h + 2:
                    # far from the ring: settle which side we are on (fast crossing through a gap)
                    if side < 0 and d > R:
                        ball.side[ring.idx] = 1
                        self._escape(ring, ball, "gap")
                    elif side > 0 and d < R:
                        ball.side[ring.idx] = -1
                    continue
                open_here = ring.is_open_at(phi)
                if side < 0:
                    if open_here:
                        if d - r > R + h:
                            ball.side[ring.idx] = 1
                            self._escape(ring, ball, "gap")
                    elif d + r > R - h:
                        if d >= R and ring.gap_open and ring.gaps:
                            # more than half way through as the gap edge passed: it got out
                            ball.side[ring.idx] = 1
                            ball.x, ball.y = nx * (R + h + r), ny * (R + h + r)
                            self._escape(ring, ball, "gap")
                        else:
                            ball.x, ball.y = nx * (R - h - r), ny * (R - h - r)
                            self._hit_ring(ball, ring, -nx, -ny)
                else:
                    if open_here:
                        if d + r < R - h:
                            ball.side[ring.idx] = -1
                    elif d - r < R + h:
                        ball.x, ball.y = nx * (R + h + r), ny * (R + h + r)
                        self._hit_ring(ball, ring, nx, ny)
                # end caps of solid arcs
                if not ring.broken:
                    for ea in ring.solid_edges():
                        px, py = R * math.cos(ea), R * math.sin(ea)
                        dx, dy = ball.x - px, ball.y - py
                        dd = math.hypot(dx, dy)
                        if dd < r + h and dd > 1e-9:
                            cx, cy = dx / dd, dy / dd
                            ball.x, ball.y = px + cx * (r + h), py + cy * (r + h)
                            self._hit_ring(ball, ring, cx, cy)
                d = math.hypot(ball.x, ball.y) or 1e-9
                nx, ny = ball.x / d, ball.y / d
                phi = math.atan2(ball.y, ball.x)
            # outermost: arena container (only after leaving all rings)
            self._arena(ball)
            # speed governor (rule of this world, deterministic)
            s = math.hypot(ball.vx, ball.vy)
            if s < self.vmin:
                k = self.vmin / max(s, 1e-6)
                ball.vx *= k; ball.vy *= k
            elif s > self.vmax:
                k = self.vmax / s
                ball.vx *= k; ball.vy *= k
        if self.ball_collide and len(self.balls) > 1:
            self._ball_ball()
        self.t = t + DT

    def _arena(self, ball: Ball):
        a = self.arena
        size = a["size"]
        if a["shape"] == "circle":
            d = math.hypot(ball.x, ball.y)
            if d + ball.r > size:
                nx, ny = ball.x / d, ball.y / d
                ball.x, ball.y = nx * (size - ball.r), ny * (size - ball.r)
                vn = ball.vx * nx + ball.vy * ny
                if vn > 0:
                    ball.vx -= 2 * vn * nx; ball.vy -= 2 * vn * ny
                    self._bounce(ball, -1)
        else:
            for axis in (0, 1):
                p = ball.x if axis == 0 else ball.y
                if abs(p) + ball.r > size:
                    sgn = 1 if p > 0 else -1
                    if axis == 0:
                        ball.x = sgn * (size - ball.r)
                        if ball.vx * sgn > 0:
                            ball.vx = -ball.vx; self._bounce(ball, -1)
                    else:
                        ball.y = sgn * (size - ball.r)
                        if ball.vy * sgn > 0:
                            ball.vy = -ball.vy; self._bounce(ball, -1)

    def _ball_ball(self):
        bs = self.balls
        for i in range(len(bs)):
            a = bs[i]
            for j in range(i + 1, len(bs)):
                b = bs[j]
                dx, dy = b.x - a.x, b.y - a.y
                dd = math.hypot(dx, dy)
                m = a.r + b.r
                if 1e-9 < dd < m:
                    # only collide balls in the same ring band
                    if a.side != b.side:
                        continue
                    nx, ny = dx / dd, dy / dd
                    ov = (m - dd) / 2
                    a.x -= nx * ov; a.y -= ny * ov
                    b.x += nx * ov; b.y += ny * ov
                    rv = (b.vx - a.vx) * nx + (b.vy - a.vy) * ny
                    if rv < 0:
                        a.vx += rv * nx; a.vy += rv * ny
                        b.vx -= rv * nx; b.vy -= rv * ny

    # ------------------------------------------------------------ run
    def snapshot(self):
        return {
            "t": round(self.t, 4),
            "balls": [(round(b.x, 2), round(b.y, 2), b.color, b.bid) for b in self.balls],
            "rings": [(round(r.angle, 5), r.broken, r.hp_left, r.gap_open,
                       [(wc, ww) for _, wc, ww in r.wall_centers], round(r.r_now, 2)) for r in self.rings],
            "g": self.gravity(),
            "bounces": self.n_bounces,
            "escaped": sum(1 for r in self.rings if r.crossed_t is not None),
        }

    def run(self, max_t: float, record: bool = False, pacing: dict | None = None):
        """Simulate up to max_t seconds. With pacing, stop early on the first violation.

        Returns (ok, reason)."""
        steps_per_frame = self.substeps
        frame = 0
        last_ev = 0.0
        n_ev = 0
        total_frames = int(round(max_t * FPS))
        while frame < total_frames:
            if record:
                self.frames.append(self.snapshot())
            for _ in range(steps_per_frame):
                self.step()
            frame += 1
            if pacing is not None:
                if len(self.events) > n_ev:
                    for ev in self.events[n_ev:]:
                        gap = ev["t"] - last_ev
                        if n_ev == 0 and ev["t"] < pacing["first_min"]:
                            return False, f"first escape too early ({ev['t']:.2f}s)"
                        if n_ev == 0 and ev["t"] > pacing.get("first_max", 1e9):
                            return False, f"first escape too late ({ev['t']:.2f}s)"
                        if n_ev > 0 and gap < pacing["gap_min"]:
                            return False, f"escapes too close ({gap:.2f}s)"
                        if gap > pacing["gap_max"]:
                            return False, f"gap too long ({gap:.2f}s)"
                        last_ev = ev["t"]
                        n_ev += 1
                    if self.final_t is not None:
                        if self.final_t < pacing["final_min"]:
                            return False, f"final escape too early ({self.final_t:.2f}s)"
                        if not record:
                            return True, "ok"
                if self.final_t is None:
                    if n_ev == 0 and self.t > pacing.get("first_max", 1e9):
                        return False, "first escape too late"
                    if self.t - last_ev > pacing["gap_max"]:
                        return False, f"gap too long (>{pacing['gap_max']}s)"
                    if self.t > pacing["final_max"]:
                        return False, "no final escape in time"
        if pacing is not None and self.final_t is None:
            return False, "no final escape"
        return True, "ok"


def new_sim(level: dict, seed: int):
    """The right simulation for a level: crowd formats (thousands of balls) use engine.crowd."""
    if level.get("crowd"):
        from engine.crowd import CrowdSim
        return CrowdSim(level, seed)
    return Sim(level, seed)


# final escape window is 47-51 s; with a 5-7 s outro and a 55-59 s total the usable window is 48-51 s
PACING = {"first_min": 2.0, "gap_min": 1.5, "gap_max": 14.0, "final_min": 48.0, "final_max": 51.0}
# short clips (level["pace"] == "short"): first ring breaks within 4 s, last at 26-30 s, 1.5-1.9 s outro
PACING_SHORT = {"first_min": 1.0, "first_max": 4.0, "gap_min": 1.0, "gap_max": 7.0, "final_min": 26.0,
                "final_max": 30.0}


def pacing_for(level: dict) -> dict:
    return PACING_SHORT if level.get("pace") == "short" else PACING


def search_seed(level: dict, base_seed: int, max_tries: int = 3000, pacing: dict = PACING, log=None):
    """Try seeds until the pacing rules hold. Returns (seed, sim, tries) or (None, None, tries)."""
    reasons: dict[str, int] = {}
    for i in range(max_tries):
        seed = base_seed + i
        sim = new_sim(level, seed)
        ok, why = sim.run(pacing["final_max"] + 0.1, pacing=pacing)
        if ok:
            return seed, sim, i + 1, reasons
        key = why.split(" (")[0]
        reasons[key] = reasons.get(key, 0) + 1
    return None, None, max_tries, reasons
