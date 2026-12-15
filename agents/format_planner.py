"""Format Planner: today's formats from the Format Library, using the Analyst's weights
with at least 20 % exploration. No format twice on the same day."""
from __future__ import annotations

import json
import random
from datetime import date

from agents.contracts import config, data_dir, load_lib, read_jsonl

NAME = "format_planner"
INPUT = {"date": "str", "count": "int", "seed": "int", "exclude": "?list"}
OUTPUT = {"formats": "list", "probabilities": "dict"}


def load_weights() -> dict:
    p = data_dir() / "weights.json"
    if p.exists():
        return json.loads(p.read_text())
    return {"formats": {}, "themes": {}, "slots": {}}


def probabilities(on_date: str, exclude: list) -> dict:
    formats = [f for f in load_lib("formats.json") if f not in exclude]
    w = load_weights().get("formats", {})
    eps = max(0.2, config().get("exploration", 0.2))
    d0 = date.fromisoformat(on_date)
    # rotation: formats used in the last 3 days are less likely (yesterday x0.3, 2 days x0.55, 3 days x0.8)
    damp = {1: 0.3, 2: 0.55, 3: 0.8}
    recent: dict[str, float] = {}
    for r in read_jsonl(data_dir() / "history.jsonl"):
        age = (d0 - date.fromisoformat(r["date"])).days
        if age in damp:
            recent[r["format"]] = min(recent.get(r["format"], 1.0), damp[age])
    raw = {f: max(0.05, w.get(f, 1.0)) * recent.get(f, 1.0) for f in formats}
    tot = sum(raw.values())
    return {f: (1 - eps) * raw[f] / tot + eps / len(formats) for f in formats}


def run(inp: dict) -> dict:
    rng = random.Random(inp["seed"])
    exclude = list(inp.get("exclude") or [])
    chosen, probs0 = [], probabilities(inp["date"], exclude)
    for _ in range(inp["count"]):
        p = probabilities(inp["date"], exclude + chosen)
        fs = list(p)
        chosen.append(rng.choices(fs, weights=[p[f] for f in fs], k=1)[0])
    return {"formats": chosen, "probabilities": {k: round(v, 4) for k, v in probs0.items()}}
