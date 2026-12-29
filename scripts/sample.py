"""Make one sample video of a format in a throw-away sandbox (no registries touched, nothing posted).

  python scripts/sample.py --format overflow --seed 11 --out samples
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--format", required=True)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--date", default="2027-01-04")
    ap.add_argument("--out", default="samples")
    ap.add_argument("--preset", default="medium")
    ap.add_argument("--theme", help="force a theme from libraries/themes.json")
    ap.add_argument("--pace", choices=["short"], help="short = about 30 s trial pacing")
    a = ap.parse_args()
    box = Path(tempfile.mkdtemp(prefix="bb_sample_"))
    for sub in ("data", "runs", "work", "outbox"):
        (box / sub).mkdir()
    os.environ.update(BB_DATA_DIR=str(box / "data"), BB_RUNS_DIR=str(box / "runs"),
                      BB_WORK_DIR=str(box / "work"), BB_MAIL_OUTBOX=str(box / "outbox"))
    from agents import art_director, composer, copywriter, level_designer, physics_engineer, qa_inspector, renderer
    if a.theme:
        art_director.pick_theme = lambda *args, **kw: a.theme
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    name = f"sample-{a.format}-{a.seed}"
    t0 = time.time()
    d = level_designer.run({"date": a.date, "format": a.format, "seed": a.seed, "pace": a.pace})
    p = physics_engineer.run({"level": d["level"], "base_seed": a.seed * 1000})
    if not p["ok"]:
        sys.exit(f"pacing failed: {p['reasons']}")
    art = art_director.run({"date": a.date, "slot_index": 0, "level": d["level"], "physics": p, "seed": a.seed})
    c = composer.run({"seed": a.seed, "out_wav": str(box / f"{name}.wav"), "total_s": p["total_s"],
                      "final_t": p["final_t"], "bounces": p["bounce_notes"], "escapes": p["events"]})
    t1 = time.time()
    r = renderer.run({"level": d["level"], "seed": p["seed"], "physics": p, "art": art["art"], "wav": c["wav"],
                      "out_mp4": str(out / f"{name}.mp4"), "preset": a.preset})
    t2 = time.time()
    q = qa_inspector.run({"mp4": r["mp4"], "physics": p, "level": d["level"], "fingerprint": d["fingerprint"],
                          "render": r, "contact_sheet": str(out / f"{name}_sheet.jpg")})
    cw = copywriter.run({"level": d["level"], "physics": p, "art": art["art"], "seed": a.seed, "number": 1})
    rep = {"mp4": r["mp4"], "title": cw["title"], "description": cw["description"], "hook": art["art"]["hook"],
           "theme": art["theme"], "final_t": p["final_t"], "balls_end": p.get("balls_end"), "killed": p.get("killed"),
           "hp": [x.get("hp") for x in d["level"]["rings"]], "qa_passed": q["passed"],
           "qa_failed": [k for k, ok in q["checks"].items() if not ok],
           "design_and_physics_s": round(t1 - t0), "render_s": round(t2 - t1)}
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
