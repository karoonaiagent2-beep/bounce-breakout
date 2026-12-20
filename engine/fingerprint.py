"""Level fingerprints (exact duplicate) and feature vectors (near-duplicate)."""
from __future__ import annotations

import hashlib
import json
import math

MECHANICS = ["constant_spin", "swing", "blink", "twin_gaps", "triple_gaps", "tiny_gap", "turbo_spin",
             "reverse_every", "accelerating", "spiral_alignment", "moving_walls", "bouncy_sticky",
             "gravity_per_ring", "ball_splits", "ring_hp", "saw", "polygon_rings", "gears"]
FORMATS = ["classic", "named_stages", "race", "countdown", "guess_winner", "chain_reaction", "maze_rings",
           "gravity_flip", "shrinking_arena", "boss_ring", "overflow", "saw_split"]


def _r(x, step):
    return round(round(x / step) * step, 4)


def canonical(level: dict) -> dict:
    """Canonical form with the rounding from the spec: radius 10 px, speed 0.1 rad/s, gap width 0.02 rad."""
    rings = []
    for r in level["rings"]:
        law = r["law"]
        rings.append({
            "radius": _r(r["radius"], 10),
            "thickness": _r(r["thickness"], 2),
            "gaps": sorted([{"center": _r(c % (2 * math.pi), 0.02), "width": _r(w, 0.02)} for c, w in r["gaps"]],
                           key=lambda g: g["center"]),
            "law": law["type"],
            "speed": _r(law.get("speed", 0.0), 0.1),
            "direction": law.get("dir", 1),
            "rule": r.get("mechanic", ""),
            "hp": r.get("hp"),
            "blink": None if not r.get("blink") else _r(r["blink"]["period"], 0.1),
            "walls": len(r.get("walls", [])),
            "restitution": _r(r.get("restitution", 1.0), 0.05),
            "sticky": bool(r.get("sticky")),
            "gravity": None if not r.get("gravity") else [_r(g, 50) for g in r["gravity"]],
        })
    b = level["balls"]
    return {
        "format": level["format"],
        "ring_count": len(rings),
        "rings": rings,
        "balls": {"count": b["count"], "radius": _r(b["radius"], 1), "restitution": _r(b.get("restitution", 1.0), 0.05)},
        "gravity": [_r(g, 50) for g in level.get("gravity", (0, 0))],
        "gravity_flip": level.get("gravity_flip_period"),
        "arena": level.get("arena", {}).get("shape", "circle"),
        "win": level.get("win", "escape_all"),
    }


def fingerprint(level: dict) -> str:
    c = canonical(level)
    if level.get("saws"):   # only crowd levels with saws carry this key, so older fingerprints stay valid
        c["saws"] = [[s.get("kind", "saw"), _r(s["orbit"], 0.05), _r(s["speed"], 0.1), _r(s["radius"], 2)]
                     for s in level["saws"]]
    if any(r.get("sides") for r in level["rings"]):
        c["sides"] = [r.get("sides", 0) for r in level["rings"]]
    blob = json.dumps(c, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


def features(level: dict) -> list[float]:
    """Centred feature vector so cosine similarity is meaningful (values roughly in [-1, 1])."""
    rings = level["rings"]
    n = len(rings)
    gaps = [w for r in rings for _, w in r["gaps"]]
    speeds = [r["law"].get("speed", 0.0) for r in rings]
    mean = lambda xs: sum(xs) / len(xs) if xs else 0.0
    std = lambda xs: math.sqrt(mean([(x - mean(xs)) ** 2 for x in xs])) if xs else 0.0
    g = level.get("gravity", (0, 0))
    v = [
        (n - 8) / 4,
        (mean([r["radius"] for r in rings]) - 250) / 60,
        (mean([r["thickness"] for r in rings]) - 11) / 3,
        (mean(gaps) - 0.6) / 0.4,
        (len(gaps) / n - 1.5) / 1.0,
        (mean(speeds) - 1.2) / 0.8,
        (std(speeds) - 0.4) / 0.4,
        (level["balls"]["count"] - 2) / 1.5,
        (level["balls"]["radius"] - 11) / 4,
        (math.hypot(*g) - 1200) / 600,
        1.0 if level.get("arena", {}).get("shape") == "square" else -1.0,
    ]
    mech = set(level.get("mechanics", []))
    v += [0.5 if m in mech else -0.5 for m in MECHANICS]
    v += [0.5 if level["format"] == f else -0.5 for f in FORMATS]
    return [round(x, 4) for x in v]


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0
