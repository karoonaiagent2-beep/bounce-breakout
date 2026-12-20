"""Crowd physics: hundreds to thousands of balls, vectorised with numpy.

Used by the "overflow" and "saw_split" formats. The rules of this world:

* Every ring is solid and has hit points. All balls live inside the innermost
  ring that is still standing; every ball that hits it takes one hit point off.
* A ball that hits the wall splits in two (after a short cooldown) and both
  halves change colour, until the current space is comfortably full.
* In "saw_split", spinning saws orbit inside the arena and destroy any ball they touch.
* When the last ring breaks, the crowd floods into the arena.

Pacing is solved by level design, not by editing the run: one tuning run with
open-ended hit points records how many hits each ring has taken at its target
time, and those numbers become the rings' hit points. Replaying the level with
them reproduces the tuning run exactly, frame for frame (same Python + numpy build).
"""
from __future__ import annotations

import math
import random

import numpy as np

from engine.physics import FPS, TAU, Ring, Sim

CROWD_SUBSTEPS = 4
CDT = 1.0 / (FPS * CROWD_SUBSTEPS)
HARD_CAP = 2400
PACK = 0.42            # stop splitting once balls cover this share of the space they are in
SPLIT_COOLDOWN = 0.35  # seconds between two splits of the same ball
IMPACT = 250.0         # px/s into the wall: slower contact is resting, not a hit


class CrowdSim(Sim):
    substeps = CROWD_SUBSTEPS

    def __init__(self, level: dict, seed: int, solve_targets: list | None = None):
        # the run is fixed by the level (its own sim_seed), so every seed gives the same honest run
        self.level = level
        self.seed = seed
        self.rng = random.Random(level.get("sim_seed", seed))
        self.fmt = level["format"]
        self.break_on_cross = True
        self.base_g = tuple(level.get("gravity", (0.0, 0.0)))
        self.flip_period = None
        self.vmin = level.get("vmin", 120.0)
        self.vmax = level.get("vmax", 1300.0)
        self.friction = level.get("friction", 0.08)
        self.arena = level.get("arena", {"shape": "circle", "size": 450})
        self.solve = solve_targets
        self.solved_hp: list[int] = []
        g_off = self.rng.uniform(0, TAU)
        self.rings: list[Ring] = []
        for i, rs in enumerate(level["rings"]):
            law = dict(rs["law"])
            law["phase"] = law.get("phase", 0.0) + g_off + self.rng.uniform(-0.6, 0.6)
            ring = Ring(idx=i, radius=rs["radius"], thickness=rs["thickness"], gaps=[], law=law,
                        restitution=rs.get("restitution", 1.0), hp=rs.get("hp"),
                        label=rs.get("label", ""), mechanic=rs.get("mechanic", ""))
            ring.hp_left = None if solve_targets is not None else ring.hp
            ring.update(0.0)
            self.rings.append(ring)
        self.hits = [0] * len(self.rings)
        self.sides = [int(rs.get("sides", 0)) for rs in level["rings"]]   # 0 = circle, 5/6/8 = polygon
        b = level["balls"]
        self.r = float(b["radius"])
        self.ncol = int(level.get("colors", 6))
        a = self.rng.uniform(0, TAU)
        spd = self.rng.uniform(0.5, 0.7) * self.vmax
        rr = self.rng.uniform(0.1, 0.4) * self.rings[0].radius
        self.x = np.array([rr * math.cos(a)])
        self.y = np.array([rr * math.sin(a)])
        th = self.rng.uniform(0, TAU)
        self.vx = np.array([spd * math.cos(th)])
        self.vy = np.array([spd * math.sin(th)])
        self.col = np.zeros(1, dtype=np.int16)
        self.cool = np.zeros(1)
        self.saws = [dict(s) for s in level.get("saws", [])]
        self.saw_pos: list[tuple] = []
        self.killed = 0
        self.splits = 0
        self.peak = 1
        self.t = 0.0
        self.events: list[dict] = []
        self.bounces: list[tuple] = []
        self.n_bounces = 0
        self.winner = None
        self.final_t = None
        self.frames: list[dict] = []
        self._last_note = -1.0
        self._update_saws()

    # ------------------------------------------------------------ helpers
    @property
    def balls(self):   # count-compatible with Sim.balls
        return range(len(self.x))

    def _inner(self):
        for ring in self.rings:
            if not ring.broken:
                return ring
        return None

    def _space(self):
        """Radius limit for ball centres, and the area of the space."""
        ring = self._inner()
        if ring is not None:
            R = ring.r_now - ring.thickness / 2
            k = self.sides[ring.idx]
            if k:
                return ring, R - self.r, 0.5 * k * R * R * math.sin(TAU / k)
            return ring, R - self.r, math.pi * R * R
        s = self.arena["size"]
        area = math.pi * s * s if self.arena["shape"] == "circle" else 4 * s * s
        return None, s - self.r, area

    def _update_saws(self):
        ring, lim, _ = self._space()
        self.saw_pos = []
        for k, s in enumerate(self.saws):
            # the orbit follows the space the balls are in, so the saws keep hunting as it grows
            orb = s["orbit"] * (lim + self.r)
            s["_orb"] = s.get("_orb", orb) + (orb - s.get("_orb", orb)) * min(1.0, CDT * 1.5)
            a = s["phase"] + s["speed"] * self.t
            gear = 1 if s.get("kind") == "gear" else 0
            self.saw_pos.append((s["_orb"] * math.cos(a), s["_orb"] * math.sin(a), s["radius"], s["spin"] * self.t,
                                 gear, s["spin"]))

    # ------------------------------------------------------------ physics
    def step(self):
        t = self.t
        for ring in self.rings:
            if not ring.broken:
                ring.update(t)
        gx, gy = self.base_g
        x, y, vx, vy = self.x, self.y, self.vx, self.vy
        vx += gx * CDT
        vy += gy * CDT
        x += vx * CDT
        y += vy * CDT
        ring, lim, area = self._space()
        if ring is not None and self.sides[ring.idx]:
            self._poly_wall(ring, area)
        elif ring is not None or self.arena["shape"] == "circle":
            d = np.hypot(x, y)
            hit = d > lim
            if hit.any():
                idx = np.nonzero(hit)[0]
                dd = np.maximum(d[idx], 1e-9)
                nx, ny = -x[idx] / dd, -y[idx] / dd       # normal points inward, toward the ball
                x[idx] = -nx * lim
                y[idx] = -ny * lim
                vn = vx[idx] * nx + vy[idx] * ny
                inc = vn < 0
                impact = vn < -IMPACT   # real impacts, not balls resting on the wall
                e = ring.restitution if ring is not None else 1.0
                vx[idx] -= np.where(inc, (1 + e) * vn * nx, 0.0)
                vy[idx] -= np.where(inc, (1 + e) * vn * ny, 0.0)
                if ring is not None:
                    tx, ty = -ny, nx
                    vt = vx[idx] * tx + vy[idx] * ty
                    surf = -ring.omega * ring.r_now
                    dv = np.where(inc, self.friction * (surf - vt), 0.0)
                    vx[idx] += dv * tx
                    vy[idx] += dv * ty
                self._on_hits(idx[impact], ring, area)
        else:
            s = lim
            hits = []
            for arr, varr in ((x, vx), (y, vy)):
                over = np.abs(arr) > s
                if over.any():
                    idx = np.nonzero(over)[0]
                    sg = np.sign(arr[idx])
                    arr[idx] = sg * s
                    out = varr[idx] * sg > 0
                    hits.append(idx[varr[idx] * sg > IMPACT])
                    varr[idx] = np.where(out, -varr[idx], varr[idx])
            if hits:
                self._on_hits(np.concatenate(hits), None, area)
        if self.saws:
            self._update_saws()
            self._gear_bounce(area)
            if self.t >= self.level.get("saw_start", 4.0):
                self._saw_cut()
        if len(self.x) > 1:
            self._collide()
        s = np.hypot(self.vx, self.vy)
        k = np.ones_like(s)
        lo, hi = s < self.vmin, s > self.vmax
        k[lo] = self.vmin / np.maximum(s[lo], 1e-6)
        k[hi] = self.vmax / s[hi]
        self.vx *= k
        self.vy *= k
        self.t = t + CDT

    def _on_hits(self, idx: np.ndarray, ring, area: float):
        n = len(idx)
        if n == 0:
            return
        self.n_bounces += n
        if self.t - self._last_note > 0.08:
            self.bounces.append((round(self.t, 4), int(self.col[idx[0]]), -1 if ring is None else ring.idx))
            self._last_note = self.t
        # split + colour change (cooldown per ball)
        ready = idx[self.cool[idx] <= self.t]
        if len(ready):
            self.col[ready] = (self.col[ready] + 1) % self.ncol
            self.cool[ready] = self.t + SPLIT_COOLDOWN
            cap = min(HARD_CAP, int(PACK * area / (math.pi * self.r * self.r)))
            room = cap - len(self.x)
            if room > 0:
                p = ready[:room]
                ang = 0.4
                ca, sa = math.cos(ang), math.sin(ang)
                cvx = self.vx[p] * ca - self.vy[p] * sa
                cvy = self.vx[p] * sa + self.vy[p] * ca
                pvx = self.vx[p] * ca + self.vy[p] * sa
                pvy = -self.vx[p] * sa + self.vy[p] * ca
                self.vx[p], self.vy[p] = pvx, pvy
                off = 0.5 * self.r
                sp = np.maximum(np.hypot(cvx, cvy), 1e-6)
                self.x = np.concatenate([self.x, self.x[p] + cvx / sp * off])
                self.y = np.concatenate([self.y, self.y[p] + cvy / sp * off])
                self.vx = np.concatenate([self.vx, cvx])
                self.vy = np.concatenate([self.vy, cvy])
                self.col = np.concatenate([self.col, self.col[p]])
                self.cool = np.concatenate([self.cool, self.cool[p]])
                self.splits += len(p)
                self.peak = max(self.peak, len(self.x))
        if ring is None:
            return
        i = ring.idx
        self.hits[i] += n
        if self.solve is not None:
            if self.t >= self.solve[i]:
                self.solved_hp.append(self.hits[i])
                ring.hp_left = 0
                self._escape(ring, None, "hp")
        elif ring.hp_left is not None:
            ring.hp_left -= n
            if ring.hp_left <= 0:
                ring.hp_left = 0
                self._escape(ring, None, "hp")

    def _escape(self, ring, ball, how):
        if ring.crossed_t is not None:
            return
        ring.crossed_t = self.t
        ring.broken = True
        ring.broken_t = self.t
        self.events.append({"t": round(self.t, 4), "ring": ring.idx, "ball": None, "how": how,
                            "balls": int(len(self.x))})
        if ring.idx == len(self.rings) - 1:
            self.final_t = self.t

    def _poly_wall(self, ring, area: float):
        """Regular polygon ring (circumradius = ring radius), rotating with the ring."""
        k = self.sides[ring.idx]
        seg = TAU / k
        ap = ring.r_now * math.cos(math.pi / k) - ring.thickness / 2 - self.r
        x, y, vx, vy = self.x, self.y, self.vx, self.vy
        e = ring.restitution
        impacts = []
        for j in range(k):
            a = ring.angle + (j + 0.5) * seg
            nx, ny = math.cos(a), math.sin(a)          # outward normal of edge j
            p = x * nx + y * ny
            over = p > ap
            if not over.any():
                continue
            idx = np.nonzero(over)[0]
            push = p[idx] - ap
            x[idx] -= push * nx
            y[idx] -= push * ny
            vn = vx[idx] * nx + vy[idx] * ny
            inc = vn > 0
            vx[idx] -= np.where(inc, (1 + e) * vn * nx, 0.0)
            vy[idx] -= np.where(inc, (1 + e) * vn * ny, 0.0)
            tx, ty = -ny, nx
            vt = vx[idx] * tx + vy[idx] * ty
            surf = ring.omega * (x[idx] * nx + y[idx] * ny)   # wall speed along the edge
            dv = np.where(inc, self.friction * (surf - vt), 0.0)
            vx[idx] += dv * tx
            vy[idx] += dv * ty
            impacts.append(idx[vn > IMPACT])
        if impacts:
            self._on_hits(np.unique(np.concatenate(impacts)), ring, area)

    def _gear_bounce(self, area: float):
        """Spinning gears: solid, they fling balls along their spin. A hard hit splits the ball too."""
        for (gx, gy, gr, _, gear, spin) in self.saw_pos:
            if not gear:
                continue
            x, y, vx, vy = self.x, self.y, self.vx, self.vy
            dx, dy = x - gx, y - gy
            d = np.hypot(dx, dy)
            m = gr + self.r
            over = d < m
            if not over.any():
                continue
            idx = np.nonzero(over)[0]
            dd = np.maximum(d[idx], 1e-9)
            nx, ny = dx[idx] / dd, dy[idx] / dd
            x[idx] = gx + nx * m
            y[idx] = gy + ny * m
            vn = vx[idx] * nx + vy[idx] * ny
            inc = vn < 0
            vx[idx] -= np.where(inc, 2 * vn * nx, 0.0)
            vy[idx] -= np.where(inc, 2 * vn * ny, 0.0)
            tx, ty = -ny, nx
            vt = vx[idx] * tx + vy[idx] * ty
            dv = np.where(inc, 0.35 * (spin * gr - vt), 0.0)
            vx[idx] += dv * tx
            vy[idx] += dv * ty
            self._on_hits(idx[vn < -IMPACT], None, area)

    def _saw_cut(self):
        keep = np.ones(len(self.x), dtype=bool)
        for (sx, sy, sr, _, gear, _) in self.saw_pos:
            if gear:
                continue
            keep &= np.hypot(self.x - sx, self.y - sy) > sr + self.r
        n = int((~keep).sum())
        if n:
            self.killed += n
            for name in ("x", "y", "vx", "vy", "col", "cool"):
                setattr(self, name, getattr(self, name)[keep])

    def _collide(self):
        """Ball-ball contacts with a uniform grid (cell = one ball diameter)."""
        x, y = self.x, self.y
        n = len(x)
        m = 2 * self.r
        cell = m
        ix = np.floor(x / cell).astype(np.int64)
        iy = np.floor(y / cell).astype(np.int64)
        K = 1 << 20
        key = (ix + K // 2) * K + (iy + K // 2)
        order = np.argsort(key, kind="stable")
        sk = key[order]
        ii, jj = [], []
        ar = np.arange(n)
        for ox, oy in ((0, 0), (1, 0), (0, 1), (1, 1), (1, -1)):
            nk = key + ox * K + oy
            lo = np.searchsorted(sk, nk, "left")
            hi = np.searchsorted(sk, nk, "right")
            cnt = hi - lo
            tot = int(cnt.sum())
            if tot == 0:
                continue
            a = np.repeat(ar, cnt)
            start = np.repeat(lo - np.concatenate(([0], np.cumsum(cnt)[:-1])), cnt)
            b = order[start + np.arange(tot)]
            if ox == 0 and oy == 0:
                sel = a < b
                a, b = a[sel], b[sel]
            ii.append(a)
            jj.append(b)
        if not ii:
            return
        a = np.concatenate(ii)
        b = np.concatenate(jj)
        dx = x[b] - x[a]
        dy = y[b] - y[a]
        dd = np.hypot(dx, dy)
        sel = (dd < m) & (dd > 1e-9)
        if not sel.any():
            return
        a, b, dx, dy, dd = a[sel], b[sel], dx[sel], dy[sel], dd[sel]
        nx, ny = dx / dd, dy / dd
        ov = (m - dd) * 0.5 * 0.8
        px = np.zeros(n); py = np.zeros(n)
        np.add.at(px, a, -nx * ov); np.add.at(py, a, -ny * ov)
        np.add.at(px, b, nx * ov); np.add.at(py, b, ny * ov)
        rv = (self.vx[b] - self.vx[a]) * nx + (self.vy[b] - self.vy[a]) * ny
        rv = np.minimum(rv, 0.0) * 0.98
        qx = np.zeros(n); qy = np.zeros(n)
        np.add.at(qx, a, rv * nx); np.add.at(qy, a, rv * ny)
        np.add.at(qx, b, -rv * nx); np.add.at(qy, b, -rv * ny)
        self.x += px; self.y += py
        self.vx += qx; self.vy += qy

    # ------------------------------------------------------------ recording
    def snapshot(self):
        return {
            "t": round(self.t, 4),
            "balls": [],
            "crowd": (np.stack([self.x, self.y], 1).astype(np.float32), self.col.astype(np.uint8)),
            "count": int(len(self.x)),
            "killed": int(self.killed),
            "saws": [tuple(round(v, 2) for v in s) for s in self.saw_pos],
            "rings": [(round(r.angle, 5), r.broken, r.hp_left, True, [], round(r.r_now, 2)) for r in self.rings],
            "g": self.base_g,
            "bounces": self.n_bounces,
            "escaped": sum(1 for r in self.rings if r.crossed_t is not None),
        }


def solve_hp(level: dict, final_target: float = 49.4) -> bool:
    """Set each ring's hit points so ring k breaks near its target time (level design step).

    Targets: evenly spaced, the last at final_target. Returns False if the crowd dies out
    or a ring cannot be reached (then the caller tries another sim_seed)."""
    n = len(level["rings"])
    rng = random.Random(level.get("sim_seed", 0) * 7 + 1)
    first = max(rng.uniform(5.0, 8.0), final_target - 12.5 * (n - 1))   # keep every gap under 14 s
    targets = [first + (final_target - first) * k / (n - 1) for k in range(n)]
    targets = [t + (rng.uniform(-0.8, 0.8) if 0 < k < n - 1 else 0.0) for k, t in enumerate(targets)]
    sim = CrowdSim(level, 0, solve_targets=targets)
    total = int(round((final_target + 1.5) * FPS))
    for _ in range(total):
        for _ in range(sim.substeps):
            sim.step()
        if len(sim.x) == 0:
            return False
        if sim.final_t is not None:
            break
    if len(sim.solved_hp) != n:
        return False
    for ring, hp in zip(level["rings"], sim.solved_hp):
        ring["hp"] = int(hp)
    return True
