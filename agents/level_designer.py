"""Level Designer: builds a level spec from the Mechanics Library, tunes it with
short probe simulations, fingerprints it and rejects collisions with the registry."""
from __future__ import annotations

import math
import random
import statistics
from datetime import date, timedelta
from multiprocessing import Pool

from agents.contracts import append_jsonl, data_dir, load_lib, read_jsonl
from engine.fingerprint import cosine, features, fingerprint
from engine.physics import new_sim

NAME = "level_designer"
INPUT = {"date": "str", "format": "str", "seed": "int", "avoid_mechanic_sets": "?list", "attempt": "?int",
         "pace": "?str"}
OUTPUT = {"level": "dict", "fingerprint": "str", "features": "list", "mechanics": "list"}

TAU = 2 * math.pi
LAW_MECHS = ["constant_spin", "swing", "turbo_spin", "reverse_every", "accelerating"]
SHORT_RINGS = (5, 6)          # short clips: fewer rings, one break every 5-6 s
SHORT_FIRST, SHORT_FINAL = 2.6, 28.0   # target break times (s) for the first and last ring
GAP_MECHS = ["blink", "twin_gaps", "triple_gaps", "tiny_gap", "moving_walls"]
GLOBAL_MECHS = ["spiral_alignment", "bouncy_sticky", "gravity_per_ring", "ball_splits", "ring_hp"]
STAGE_NAMES = {
    "constant_spin": "THE SPINNER", "swing": "THE PENDULUM", "turbo_spin": "TURBO", "reverse_every": "FLIP-FLOP",
    "accelerating": "SPEED UP", "blink": "BLINKER", "twin_gaps": "TWIN DOORS", "triple_gaps": "THREE DOORS",
    "tiny_gap": "KEYHOLE", "moving_walls": "GATEKEEPER", "ring_hp": "THE WALL", "bouncy_sticky": "GLUE",
}
COMPAT = {  # mechanics that make sense per format
    "race": ["constant_spin", "swing", "turbo_spin", "reverse_every", "accelerating", "blink", "twin_gaps",
             "triple_gaps", "moving_walls", "spiral_alignment", "bouncy_sticky", "gravity_per_ring"],
    "guess_winner": ["constant_spin", "swing", "reverse_every", "accelerating", "blink", "twin_gaps",
                     "triple_gaps", "moving_walls", "spiral_alignment", "bouncy_sticky"],
    "chain_reaction": [m for m in LAW_MECHS + GAP_MECHS + ["spiral_alignment", "bouncy_sticky", "gravity_per_ring"]],
    "maze_rings": LAW_MECHS + ["moving_walls", "twin_gaps", "triple_gaps", "blink", "bouncy_sticky"],
    "boss_ring": LAW_MECHS + GAP_MECHS + ["spiral_alignment", "bouncy_sticky", "ball_splits"],
}


def _law(mech: str, rng: random.Random) -> dict:
    d = rng.choice([-1, 1])
    if mech == "swing":
        return {"type": "swing", "speed": round(rng.uniform(0.8, 1.6), 2), "dir": d,
                "amp": round(rng.uniform(1.0, 2.6), 2), "freq": round(rng.uniform(0.6, 1.5), 2)}
    if mech == "turbo_spin":
        return {"type": "constant", "speed": round(rng.uniform(2.2, 3.2), 2), "dir": d}
    if mech == "reverse_every":
        return {"type": "reverse", "speed": round(rng.uniform(0.9, 1.8), 2), "dir": d,
                "period": round(rng.uniform(1.5, 4.0), 1)}
    if mech == "accelerating":
        return {"type": "accel", "speed": round(rng.uniform(0.2, 0.6), 2), "dir": d,
                "accel": round(rng.uniform(0.02, 0.06), 3)}
    return {"type": "constant", "speed": round(rng.uniform(0.5, 1.5), 2), "dir": d}


def _swing_speed(law):  # swing has no constant speed; record peak speed for the fingerprint
    if law["type"] == "swing":
        law["speed"] = round(law["amp"] * law["freq"], 2)
    return law


def build_crowd(fmt_key: str, fmt: dict, rng: random.Random, avoid_sets: set) -> dict:
    """Overflow / Saw vs split: solid rings with hit points, one ball that splits on every hit."""
    n = rng.randint(*fmt["rings"])
    sides = rng.choice([0, 0, 5, 6, 6, 8])          # circle, or a rotating pentagon / hexagon / octagon
    want_gears = rng.random() < (0.5 if not fmt.get("saws") else 0.3)
    for _ in range(50):
        mechs = ["ball_splits", "ring_hp"] + rng.sample(LAW_MECHS, rng.randint(1, 2))
        if fmt.get("saws"):
            mechs.append("saw")
        if sides:
            mechs.append("polygon_rings")
        if want_gears:
            mechs.append("gears")
        if tuple(sorted(set(mechs))) not in avoid_sets:
            break
    mechs = list(dict.fromkeys(mechs))
    law_mechs = [m for m in mechs if m in LAW_MECHS]
    thick = round(rng.uniform(10, 15), 1)
    ball_r = round(rng.uniform(5.5, 7.0), 1)
    r_out_max = rng.uniform(380, 410)
    if sides:
        # nested polygons: each one must clear the corners of the one inside it
        c = math.cos(math.pi / sides)
        radii = [rng.uniform(125, 150)]
        while len(radii) < n:
            nxt = max(radii[-1] + 40, (radii[-1] + thick + 5 * ball_r) / c)
            if nxt > r_out_max + 20:
                break
            radii.append(nxt)
        n = len(radii)
        if n < 3:
            sides, radii, n = 0, [], max(4, n)
            mechs.remove("polygon_rings")
    if not sides:
        r_in = rng.uniform(140, 175)
        radii = [r_in + i * (r_out_max - r_in) / (n - 1) for i in range(n)]
    rings = []
    for i, R in enumerate(radii):
        m = law_mechs[i % len(law_mechs)]
        law = _swing_speed(_law(m, rng))
        if sides:   # polygons look best turning slowly
            law["speed"] = round(min(law["speed"], 1.2), 2)
        if i % 2 and rng.random() < 0.6:
            law["dir"] = -law["dir"]
        ring = {"radius": round(R, 1), "thickness": thick, "gaps": [], "law": law,
                "mechanic": "ring_hp", "label": "", "hp": None}
        if sides:
            ring["sides"] = sides
        rings.append(ring)
    g_mag = rng.uniform(550, 900)
    g_dir = math.pi / 2 + rng.uniform(-0.35, 0.35)
    level = {
        "format": fmt_key,
        "crowd": True,
        "sim_seed": rng.randrange(1, 10 ** 9),
        "mechanics": sorted(mechs),
        "rings": rings,
        "balls": {"count": 1, "radius": ball_r, "restitution": 1.0},
        "colors": 6,
        "gravity": [round(g_mag * math.cos(g_dir), 1), round(g_mag * math.sin(g_dir), 1)],
        "arena": {"shape": rng.choice(["circle", "circle", "square"]), "size": 450},
        "win": fmt["win"],
        "break_on_cross": True,
        "spawn_on_escape": False,
        "split_on_escape": False,
        "spiral": False,
        "vmin": round(rng.uniform(120, 200)),
        "vmax": round(rng.uniform(1150, 1400)),
        "friction": round(rng.uniform(0.05, 0.12), 3),
    }
    if fmt.get("saws"):
        k = rng.choice([1, 1, 2])
        ph = rng.uniform(0, TAU)
        level["saws"] = [{"orbit": round(rng.uniform(0.35, 0.55), 2), "phase": round(ph + j * math.pi, 3),
                          "speed": round(rng.uniform(0.6, 1.3) * rng.choice([-1, 1]), 2),
                          "radius": round(rng.uniform(32, 46) / k ** 0.3, 1), "spin": round(rng.uniform(5, 9), 1)}
                         for j in range(k)]
        level["saw_start"] = round(rng.uniform(3.0, 5.0), 1)
    if want_gears:
        k = 1 if fmt.get("saws") else rng.choice([1, 1, 2])
        ph = rng.uniform(0, TAU)
        level.setdefault("saws", [])
        for j in range(k):
            centre = k == 1 and rng.random() < 0.5
            level["saws"].append({"kind": "gear", "orbit": 0.0 if centre else round(rng.uniform(0.3, 0.5), 2),
                                  "phase": round(ph + j * math.pi, 3),
                                  "speed": round(rng.uniform(0.15, 0.45) * rng.choice([-1, 1]), 2),
                                  "radius": round(rng.uniform(38, 56) / k ** 0.3, 1),
                                  "spin": round(rng.uniform(2.0, 4.0) * rng.choice([-1, 1]), 2)})
    return level


def build(fmt_key: str, rng: random.Random, avoid_sets: set, pace: str | None = None) -> dict:
    formats = load_lib("formats.json")
    fmt = formats[fmt_key]
    if fmt.get("crowd"):
        return build_crowd(fmt_key, fmt, rng, avoid_sets)
    short = pace == "short"
    lo, hi = SHORT_RINGS if short else fmt["rings"]
    n = rng.randint(lo, hi)
    pool = COMPAT.get(fmt_key, LAW_MECHS + GAP_MECHS + GLOBAL_MECHS)
    for _ in range(50):
        if fmt.get("per_ring_mechanic"):
            k = min(n, rng.randint(4, 6))
            mechs = rng.sample([m for m in pool if m in STAGE_NAMES], k)
        else:
            laws = [m for m in pool if m in LAW_MECHS]
            others = [m for m in pool if m not in LAW_MECHS]
            mechs = rng.sample(laws, rng.randint(1, 2)) + rng.sample(others, rng.randint(1, 2))
        if fmt_key == "maze_rings" and "moving_walls" not in mechs:
            mechs.append("moving_walls")
        if fmt_key == "boss_ring" and "ring_hp" not in mechs:
            mechs.append("ring_hp")
        key = tuple(sorted(set(mechs)))
        if key not in avoid_sets:
            break
    mechs = list(dict.fromkeys(mechs))

    nballs_hint = fmt["balls"] if isinstance(fmt["balls"], int) else max(fmt["balls"])
    r_in = rng.uniform(95, 125) if nballs_hint == 1 else rng.uniform(165, 190)   # room for several balls
    r_out = rng.uniform(370, 400)
    thick = round(rng.uniform(8, 14), 1)
    shrink = rng.uniform(0.004, 0.007) if fmt.get("shrink") else 0.0
    shrink_min = 0.62 if shrink else 1.0
    spacing = (r_out - r_in) / (n - 1) * (shrink_min if shrink else 1.0)
    ball_r = round(max(9.0, min(17.0, (spacing - thick) * (0.42 if nballs_hint == 1 else 0.28))), 1)

    nballs = fmt["balls"] if isinstance(fmt["balls"], int) else rng.randint(*fmt["balls"])
    g_mag = rng.uniform(1100, 1900)
    g_dir = rng.choice([math.pi / 2, math.pi / 2, math.pi / 2 + rng.uniform(-0.5, 0.5)])
    gravity = (round(g_mag * math.cos(g_dir), 1), round(g_mag * math.sin(g_dir), 1))

    law_mechs = [m for m in mechs if m in LAW_MECHS] or ["constant_spin"]
    gap_mechs = [m for m in mechs if m in GAP_MECHS]
    spiral = "spiral_alignment" in mechs
    spiral_step = rng.uniform(0.3, 0.7) * rng.choice([-1, 1])
    spiral_law = _law(law_mechs[0], rng)

    rings = []
    for i in range(n):
        R = r_in + i * (r_out - r_in) / (n - 1)
        eff = 0.45 * (R / 250) ** 0.3
        ring = {"radius": round(R, 1), "thickness": thick, "mechanic": "", "label": ""}
        if fmt.get("per_ring_mechanic"):
            m = mechs[i % len(mechs)]
            ring["mechanic"] = m
            ring["label"] = f"STAGE {i + 1}: {STAGE_NAMES[m]}"
            ring_law_mech = m if m in LAW_MECHS else "constant_spin"
            ring_gap_mech = m if m in GAP_MECHS else None
            ring_hp = m == "ring_hp"
            ring_sticky = m == "bouncy_sticky"
        else:
            ring_law_mech = law_mechs[i % len(law_mechs)]
            ring_gap_mech = gap_mechs[i % len(gap_mechs)] if gap_mechs and (i % 2 == 0 or len(gap_mechs) > 1) else None
            ring_hp = "ring_hp" in mechs and i % 3 == 1
            ring_sticky = "bouncy_sticky" in mechs and i % 2 == 1
            if i == 0 and nballs > 1:
                ring_gap_mech = None     # several balls start here: keep the first door single
            ring["mechanic"] = ring_gap_mech or ring_law_mech
        if spiral:
            law = dict(spiral_law)
            law["phase"] = round(i * spiral_step, 3)
        else:
            law = _law(ring_law_mech, rng)
            if i % 2 and rng.random() < 0.6:
                law["dir"] = -law["dir"]
        ring["law"] = _swing_speed(law)
        if fmt.get("maze") or ring_gap_mech == "triple_gaps":
            k = 3 if ring_gap_mech == "triple_gaps" or (fmt.get("maze") and rng.random() < 0.5) else 2
        elif ring_gap_mech == "twin_gaps":
            k = 2
        else:
            k = 1
        base = rng.uniform(0, TAU)
        per = eff / k ** 0.6
        if ring_gap_mech == "tiny_gap":
            per = 0.16
            ring["gap_cap"] = 0.22
        ring["gaps"] = [[round((base + j * TAU / k) % TAU, 3), round(per + 2 * ball_r / R, 3)] for j in range(k)]
        if ring_gap_mech == "blink":
            ring["blink"] = {"period": round(rng.uniform(1.5, 3.5), 1), "duty": round(rng.uniform(0.4, 0.65), 2),
                             "phase": round(rng.uniform(0, 3), 2)}
            ring["gaps"] = [[g[0], round(g[1] * 1.3, 3)] for g in ring["gaps"]]
        if ring_gap_mech == "moving_walls" or (fmt.get("maze") and rng.random() < 0.5):
            ring["gaps"] = [[g[0], round(g[1] + 0.35, 3)] for g in ring["gaps"]]
            ring["walls"] = [{"gap": j, "width": 0.22, "amp": round(ring["gaps"][j][1] * 0.4, 3),
                              "freq": round(rng.uniform(1.0, 2.5), 2), "phase": round(rng.uniform(0, TAU), 2)}
                             for j in range(len(ring["gaps"]))]
        if ring_hp:
            ring["hp"] = rng.randint(8, 16)
            ring["gaps"] = []
            ring.pop("walls", None)      # a solid ring has no gap for a wall to guard
        if ring_sticky:
            ring["sticky"] = True
            ring["restitution"] = 0.8
        elif "bouncy_sticky" in mechs:
            ring["restitution"] = 1.1
        if "gravity_per_ring" in mechs:
            ang = math.pi / 2 + (i % 4) * math.pi / 2 * rng.choice([1, -1]) * (0 if i == 0 else 1)
            mag = rng.uniform(900, 1900)
            ring["gravity"] = [round(mag * math.cos(ang), 1), round(mag * math.sin(ang), 1)]
        if shrink:
            ring["shrink"] = round(shrink, 4)
            ring["shrink_min"] = shrink_min
        rings.append(ring)

    if nballs > 1:
        # several balls: doors open on a timer (blink) so the race keeps a steady rhythm
        if "blink" not in mechs:
            mechs.append("blink")
        per = 48.0 / n
        for ring in rings:
            if ring.get("gaps") and not ring.get("blink"):
                ring["blink"] = {"period": round(rng.uniform(0.8, 1.15) * per, 1),
                                 "duty": round(rng.uniform(0.16, 0.26), 2), "phase": round(rng.uniform(0, per), 2)}
                ring["gaps"] = [[g[0], round(g[1] * 1.6, 3)] for g in ring["gaps"]]
    if fmt.get("boss"):
        boss = rings[-1]
        boss.update({"gaps": [], "hp": rng.randint(15, 30), "label": "BOSS", "mechanic": "ring_hp",
                     "thickness": round(thick * 1.8, 1)})
        boss.pop("walls", None); boss.pop("blink", None)

    level = {
        "format": fmt_key,
        "mechanics": sorted(mechs),
        "rings": rings,
        "balls": {"count": nballs, "radius": ball_r, "restitution": 1.0},
        "gravity": list(gravity),
        "arena": {"shape": rng.choice(["circle", "circle", "square"]), "size": 450},
        "win": fmt["win"],
        "break_on_cross": fmt["break_on_cross"],
        "spawn_on_escape": bool(fmt.get("spawn_on_escape")),
        "split_on_escape": "ball_splits" in mechs,
        "spiral": spiral,
        "vmin": round(rng.uniform(800, 1000)),
        "vmax": round(rng.uniform(1600, 1900)),
        "friction": round(rng.uniform(0.08, 0.16), 3),
    }
    if short:
        level["pace"] = "short"
    if fmt.get("gravity_flip"):
        level["gravity_flip_period"] = round(rng.uniform(2.0, 3.5) if short else rng.uniform(3.0, 6.0), 1)
    if fmt_key == "countdown":
        level["timer_s"] = round(rng.uniform(26.5, 31.0) if short else rng.uniform(46.0, 53.0), 1)
    return level


# ------------------------------------------------------------------ tuning
def _probe(args):
    level, seed = args
    sim = new_sim(level, seed)
    horizon = 38.0 if level.get("pace") == "short" else 62.0
    sim.run(horizon)
    out, last = {}, 0.0
    for ev in sim.events:
        out[ev["ring"]] = ev["t"] - last
        last = ev["t"]
    done = {ev["ring"] for ev in sim.events}
    for i in range(len(level["rings"])):
        if i not in done:
            out[i] = max(horizon - last, 16.0)   # censored: not reached in time
            break
    return out


def tune(level: dict, rounds: int = 8, k: int = 32, procs: int = 4) -> dict:
    """Adjust gap widths / spin speeds / hit points so the median time spent on each ring
    is near 48 s / rings. This is level design (no seed is chosen here)."""
    n = len(level["rings"])
    short = level.get("pace") == "short"
    targets = [SHORT_FIRST] + [(SHORT_FINAL - SHORT_FIRST) / (n - 1)] * (n - 1) if short else [48.0 / n] * n
    br = level["balls"]["radius"]
    with Pool(procs) as pool:
        for rd in range(rounds):
            res = pool.map(_probe, [(level, 7919 * rd + s) for s in range(k)])
            worst = 0.0
            for i, ring in enumerate(level["rings"]):
                xs = [r[i] for r in res if i in r]
                if len(xs) < 4:
                    continue
                m = statistics.median(xs)
                tgt = targets[i] * (0.6 if ring.get("blink") and level["balls"]["count"] > 1 else 1.0)
                f = min(1.8, max(0.55, (m / tgt) ** 0.6))
                worst = max(worst, abs(math.log(m / tgt)))
                if ring.get("hp"):
                    ring["hp"] = max(3, int(round(ring["hp"] / f)))
                    continue
                R = ring["radius"]
                cap = ring.get("gap_cap", 2.0 / max(1, len(ring["gaps"])))
                new = []
                for c, w in ring["gaps"]:
                    extra = 2 * br / R + (0.35 if ring.get("walls") else 0.0)
                    eff = (w - extra) * f
                    if eff > cap and f > 1:
                        ring["law"]["speed"] = round(min(3.4, ring["law"]["speed"] * f), 2)
                    new.append([c, round(min(cap, max(0.05, eff)) + extra, 3)])
                ring["gaps"] = new
                for w in ring.get("walls", []):
                    w["amp"] = round(ring["gaps"][w["gap"]][1] * 0.4, 3)
            if rd >= 3 and worst < 0.35:
                break
    level["_tune_error"] = round(worst, 3)
    return level


# ------------------------------------------------------------------ uniqueness
def check_unique(level: dict, fp: str, feats: list, on_date: str):
    reg = read_jsonl(data_dir() / "levels.jsonl")
    d0 = date.fromisoformat(on_date)
    mset = sorted(level["mechanics"])
    for row in reg:
        if row["fingerprint"] == fp:
            return False, "fingerprint collision"
        age = (d0 - date.fromisoformat(row["date"])).days
        if age <= 90 and cosine(feats, row["features"]) > 0.92:
            return False, f"near-duplicate of {row['fingerprint'][:10]} (cosine > 0.92)"
        if age <= 14 and sorted(row["mechanics"]) == mset:
            return False, "same mechanics set used in the last 14 days"
    return True, "ok"


def recent_mechanic_sets(on_date: str, days: int = 14) -> set:
    d0 = date.fromisoformat(on_date)
    out = set()
    for row in read_jsonl(data_dir() / "levels.jsonl"):
        if (d0 - date.fromisoformat(row["date"])).days <= days:
            out.add(tuple(sorted(row["mechanics"])))
    return out


def register(level: dict, fp: str, feats: list, on_date: str, video_id: str, seed: int):
    append_jsonl(data_dir() / "levels.jsonl", {
        "date": on_date, "video_id": video_id, "fingerprint": fp, "features": feats,
        "mechanics": sorted(level["mechanics"]), "format": level["format"], "seed": seed,
    })


def run(inp: dict) -> dict:
    rng = random.Random(inp["seed"])
    avoid = set(tuple(x) for x in inp.get("avoid_mechanic_sets") or []) | recent_mechanic_sets(inp["date"])
    last_reason = ""
    for attempt in range(25):
        level = build(inp["format"], rng, avoid, inp.get("pace"))
        if level.get("crowd"):
            from engine.crowd import solve_hp
            if not solve_hp(level):     # crowd died out (saw) or a ring was never reached: new design
                last_reason = "crowd run could not reach every ring"
                continue
        else:
            tune(level)
        if level.pop("_tune_error", 0.0) > 0.8 and attempt < 6:
            last_reason = "tuning did not converge"
            continue
        fp = fingerprint(level)
        feats = features(level)
        ok, why = check_unique(level, fp, feats, inp["date"])
        if ok:
            return {"level": level, "fingerprint": fp, "features": feats, "mechanics": level["mechanics"]}
        last_reason = why
    raise RuntimeError(f"could not design a unique level: {last_reason}")
