"""Physics & Pacing Engineer: searches seeds until the simulated escapes meet the
pacing rules, then records the full run (escape + outro) for the renderer.

Honest physics: we only *choose* a seed. Every frame comes from Sim; nothing is edited."""
from __future__ import annotations

import random
from multiprocessing import Pool

from engine.physics import FPS, PACING, SUBSTEPS, Sim

NAME = "physics_engineer"
INPUT = {"level": "dict", "base_seed": "int", "max_tries": "?int"}
OUTPUT = {"ok": "bool", "seed": "?int", "tries": "int", "events": "?list", "final_t": "?float",
          "total_s": "?float", "outro_s": "?float", "reasons": "dict"}


def _try(args):
    level, seed = args
    sim = Sim(level, seed)
    ok, why = sim.run(PACING["final_max"] + 0.1, pacing=PACING)
    return seed, ok, why


def search(level: dict, base_seed: int, max_tries: int = 3000, procs: int = 4):
    reasons: dict[str, int] = {}
    with Pool(procs) as pool:
        it = pool.imap(_try, ((level, base_seed + i) for i in range(max_tries)), chunksize=4)
        for n, (seed, ok, why) in enumerate(it, 1):
            if ok:
                pool.terminate()
                return seed, n, reasons
            key = why.split(" (")[0]
            reasons[key] = reasons.get(key, 0) + 1
    return None, max_tries, reasons


def outro_length(final_t: float, seed: int) -> float:
    lo = max(5.0, 55.0 - final_t)
    hi = min(7.0, 59.0 - final_t)
    return round(random.Random(seed).uniform(lo + 0.05, hi - 0.05), 2)


def record(level: dict, seed: int, total_s: float) -> Sim:
    sim = Sim(level, seed)
    sim.run(total_s, record=True)
    return sim


def run(inp: dict) -> dict:
    level = inp["level"]
    seed, tries, reasons = search(level, inp["base_seed"], inp.get("max_tries") or 3000)
    if seed is None:
        return {"ok": False, "seed": None, "tries": tries, "reasons": reasons}
    probe = Sim(level, seed)
    probe.run(PACING["final_max"] + 0.1, pacing=PACING)
    final_t = probe.final_t
    outro = outro_length(final_t, seed)
    # whole frames only
    total = round(round((final_t + outro) * FPS) / FPS, 4)
    full = Sim(level, seed)
    full.run(total)
    bounce_count = probe.n_bounces
    return {"ok": True, "seed": seed, "tries": tries, "events": probe.events, "final_t": round(final_t, 4),
            "total_s": total, "outro_s": round(total - final_t, 4), "reasons": reasons,
            "substeps": SUBSTEPS, "winner": probe.winner, "bounces": bounce_count,
            "bounce_notes": [list(b) for b in full.bounces], "balls_end": len(probe.balls),
            "first_escape_t": probe.events[0]["t"]}
