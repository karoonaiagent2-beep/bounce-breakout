"""Art Director: theme, palette, hook text, counters and an honest outro."""
from __future__ import annotations

import json
import random
from datetime import date

from agents.contracts import data_dir, load_lib, read_jsonl

NAME = "art_director"
INPUT = {"date": "str", "slot_index": "int", "level": "dict", "physics": "dict", "seed": "int",
         "used_today": "?list", "weights": "?dict"}
OUTPUT = {"theme": "str", "art": "dict"}

RACE_COLORS = [("RED", "#ff3b3b"), ("BLUE", "#2f8bff"), ("YELLOW", "#ffd400"), ("GREEN", "#22d36b")]


def pick_theme(on_date: str, slot: int, rng: random.Random, used_today: list, weights: dict | None) -> str:
    themes = list(load_lib("themes.json"))
    hist = read_jsonl(data_dir() / "history.jsonl")
    d0 = date.fromisoformat(on_date)
    banned = set(used_today)
    for row in hist:
        age = (d0 - date.fromisoformat(row["date"])).days
        if 0 < age <= 3 and row.get("slot") == slot:
            banned.add(row["theme"])            # never same theme in same slot within 3 days
        if 0 < age <= 1:
            banned.add(row["theme"])            # and don't repeat yesterday's look at all
    cands = [t for t in themes if t not in banned] or [t for t in themes if t not in used_today]
    w = [max(0.05, (weights or {}).get(t, 1.0)) for t in cands]
    return rng.choices(cands, weights=w, k=1)[0]


def hook_text(level: dict, rng: random.Random) -> list[str]:
    bank = load_lib("phrase_bank.json")["hooks"][level["format"]]
    hist = {tuple(r.get("hook", [])) for r in read_jsonl(data_dir() / "history.jsonl")[-9:]}
    vals = {"n": len(level["rings"]), "balls": level["balls"]["count"], "timer": f"{level.get('timer_s', 0):.0f}",
            "flip": f"{level.get('gravity_flip_period', 0):g}", "hp": level["rings"][-1].get("hp") or 0,
            "saws": sum(1 for s in level.get("saws", []) if s.get("kind", "saw") == "saw")}
    opts = bank[:]
    rng.shuffle(opts)
    for tpl in opts:
        txt = tpl.format(**vals)
        lines = wrap(txt, 22)
        if tuple(lines) not in hist and len(lines) <= 2:
            return lines
    return wrap(opts[0].format(**vals), 22)[:2]


def wrap(s: str, width: int) -> list[str]:
    """One line if it fits, else two balanced lines."""
    if len(s) <= width + 4:
        return [s]
    words = s.split()
    best, cut = None, 1
    for i in range(1, len(words)):
        a, b = " ".join(words[:i]), " ".join(words[i:])
        score = max(len(a), len(b))
        if best is None or score < best:
            best, cut = score, i
    lines = [" ".join(words[:cut]), " ".join(words[cut:])]
    if max(map(len, lines)) <= width + 6:
        return lines
    return _greedy(s, width)


def _greedy(s: str, width: int) -> list[str]:
    words, lines, cur = s.split(), [], ""
    for w in words:
        if len(cur) + len(w) + (1 if cur else 0) > width:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    if cur:
        lines.append(cur)
    return lines


def run(inp: dict) -> dict:
    rng = random.Random(inp["seed"])
    level, phys = inp["level"], inp["physics"]
    themes = load_lib("themes.json")
    theme = pick_theme(inp["date"], inp["slot_index"], rng, inp.get("used_today") or [], inp.get("weights"))
    th = themes[theme]
    pal_i = rng.randrange(len(th["palettes"]))
    palette = list(th["palettes"][pal_i])
    rng.shuffle(palette)
    nb = level["balls"]["count"]
    fmt = level["format"]
    if fmt in ("race", "guess_winner"):
        ball_colors = [c for _, c in RACE_COLORS[:nb]]
        ball_names = [n for n, _ in RACE_COLORS[:nb]]
    elif level.get("crowd"):
        ball_colors = palette[:6]        # colour changes on every split: cycle through the palette
        ball_names = []
    else:
        base = "#1b1b1b" if th.get("ball_dark") else "#ffffff"
        ball_colors = [base] + palette[:5]
        ball_names = []
    # honest outro: state what the simulation produced
    final_t, bounces = phys["final_t"], phys.get("bounces", 0)
    n = len(level["rings"])
    if fmt in ("race", "guess_winner"):
        w = phys.get("winner")
        name = ball_names[w] if w is not None and w < len(ball_names) else "?"
        title = f"{name} WINS!"
        lines = [f"Out first at {final_t:.1f}s", f"{bounces:,} bounces"]
    elif fmt == "countdown":
        timer = level["timer_s"]
        if final_t <= timer:
            title = "BEAT THE CLOCK!"
            lines = [f"ESCAPED with {timer - final_t:.1f}s left", f"{bounces:,} bounces"]
        else:
            title = "ESCAPED!"
            lines = [f"...but {final_t - timer:.1f}s too late", f"{bounces:,} bounces"]
    elif fmt == "boss_ring":
        title = "BOSS DEFEATED!"
        lines = [f"ESCAPED in {final_t:.1f}s", f"{bounces:,} bounces"]
    elif fmt == "overflow":
        title = "OVERFLOW!"
        lines = [f"1 ball became {phys.get('balls_end', 1):,}", f"{n} rings broken in {final_t:.1f}s"]
    elif fmt == "saw_split":
        title = "THEY OUTGREW THE SAW!"
        lines = [f"The saw destroyed {phys.get('killed', 0):,}", f"{phys.get('balls_end', 1):,} balls broke out"]
    elif fmt == "chain_reaction":
        title = "ESCAPED!"
        lines = [f"{phys.get('balls_end', 1)} balls by the end", f"{bounces:,} bounces"]
    else:
        title = "ESCAPED!"
        lines = [f"{n} rings in {final_t:.1f}s", f"{bounces:,} bounces"]
    art = {
        "theme": theme, "palette_index": pal_i, "palette": palette,
        "bg": th["bg"], "bg_style": th["bg_style"], "glow": th["glow"], "stroke": th["stroke"],
        "font": th["font"], "text": th["text"], "accent": th["accent"],
        "text_outline": th.get("text_outline"), "ball_dark": th.get("ball_dark", False),
        "pixelate": th.get("pixelate"), "crt": th.get("crt", False),
        "ball_colors": ball_colors, "ball_names": ball_names,
        "hook": hook_text(level, rng),
        "outro": {"title": title, "lines": lines, "cta": rng.choice(load_lib("phrase_bank.json")["outro_cta"])},
    }
    return {"theme": theme, "art": art}
