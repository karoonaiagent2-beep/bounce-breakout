"""Copywriter: honest English title (<= 60 chars), 2-line description, hashtags and a
pinned-comment question, built from a phrase bank plus facts from the level. Never
reuses a title."""
from __future__ import annotations

import random

from agents.contracts import append_jsonl, data_dir, load_lib, read_jsonl

NAME = "copywriter"
INPUT = {"level": "dict", "physics": "dict", "art": "dict", "seed": "int", "number": "int"}
OUTPUT = {"title": "str", "description": "str", "hashtags_youtube": "list", "hashtags_facebook": "list",
          "pinned_comment": "str"}

BAIT = ("like if", "smash", "you won't believe", "impossible", "100%", "subscribe or")


def used_titles() -> set:
    return {r["title"].lower() for r in read_jsonl(data_dir() / "titles.jsonl")}


def facts(level, phys, art, number):
    pb = load_lib("phrase_bank.json")
    mechs = level["mechanics"] or ["constant_spin"]
    adj_mech = next((m for m in mechs if m in pb["mech_adj"]), "constant_spin")
    fmt_names = {k: v["name"] for k, v in load_lib("formats.json").items()}
    winner = None
    if art.get("ball_names") and phys.get("winner") is not None:
        winner = art["ball_names"][phys["winner"]].title()
    return {
        "n": len(level["rings"]), "balls": level["balls"]["count"],
        "mech_adj": pb["mech_adj"][adj_mech], "mech_name": pb["mech_name"][mechs[0]],
        "mech2": pb["mech_name"][mechs[1 % len(mechs)]],
        "mechs": ", ".join(pb["mech_name"][m] for m in mechs),
        "format_name": fmt_names[level["format"]], "bounces": f"{phys['bounces']:,}",
        "bounces_r": f"{phys['bounces']:,}", "secs": f"{phys['final_t']:.1f}", "num": number,
        "winner": winner or "",
        "balls_end": f"{phys.get('balls_end', 1):,}", "killed": f"{phys.get('killed', 0):,}",
    }


def run(inp: dict) -> dict:
    rng = random.Random(inp["seed"])
    level, phys, art = inp["level"], inp["physics"], inp["art"]
    pb = load_lib("phrase_bank.json")
    f = facts(level, phys, art, inp["number"])
    race = level["format"] in ("race", "guess_winner")
    crowd = bool(level.get("crowd"))
    has_saw = any(s.get("kind", "saw") == "saw" for s in level.get("saws", []))
    if crowd:
        templates = pb["title_saw"] + pb["title_crowd"][:3] if has_saw else pb["title_crowd"]
    elif race:   # several balls: never say "1 ball" / "one ball"
        templates = pb["title_race"] + [t for t in pb["title_templates"]
                                        if "1 ball" not in t.lower() and "one ball" not in t.lower()
                                        and "one bouncing ball" not in t.lower()]
    else:
        templates = pb["title_templates"]
    used = used_titles()
    order = templates[:]
    rng.shuffle(order)
    title = None
    for tpl in order:
        cand = tpl.format(**f)
        cand = cand[0].upper() + cand[1:]
        if len(cand) <= 60 and cand.lower() not in used and not any(b in cand.lower() for b in BAIT):
            title = cand
            break
    k = 2
    while title is None:  # extend with a unique, true detail
        cand = f"{rng.choice(templates).format(**f)} ({f['secs']}s)"
        if len(cand) > 60:
            cand = f"{f['format_name']}: {f['n']} rings, {f['secs']}s #{f['num']}-{k}"
        if cand.lower() not in used and len(cand) <= 60:
            title = cand
        k += 1
    l1 = rng.choice(pb["desc_line1_crowd"] if crowd else pb["desc_line1"]).format(**f)
    if crowd:
        l2 = rng.choice(pb["desc_line2_saw"] if has_saw else pb["desc_line2_crowd"]).format(**f)
    else:
        l2 = rng.choice(pb["desc_line2_race"] if race and f["winner"] else pb["desc_line2"]).format(**f)
    pool = pb["hashtags_pool"][:]
    rng.shuffle(pool)
    tags = pool[: rng.randint(2, 4)]
    yt = ["#shorts"] + tags
    fb = ["#reels"] + tags
    pinned = rng.choice(pb["pinned"])
    if crowd:
        pinned = rng.choice(pb["pinned_crowd"])
    if race:
        pinned = rng.choice(["Which color did you pick?", "Did your color win?", "Which ball were you cheering for?"])
    return {"title": title, "description": f"{l1}\n{l2}", "hashtags_youtube": yt, "hashtags_facebook": fb,
            "pinned_comment": pinned}


def register(title: str, video_id: str, on_date: str):
    append_jsonl(data_dir() / "titles.jsonl", {"date": on_date, "video_id": video_id, "title": title})
