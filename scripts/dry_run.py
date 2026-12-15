"""7-day dry run: 21 videos in a sandbox registry, approval emails written to an outbox,
simulated replies (APPROVE / REJECT / REGEN), then the acceptance report.

  python scripts/dry_run.py --start 2027-01-04 --days 7 --out dryrun
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2027-01-04")
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--out", default="dryrun")
    ap.add_argument("--preset", default="medium")
    ap.add_argument("--fresh", action="store_true")
    a = ap.parse_args()
    out = Path(a.out).resolve()
    if a.fresh and out.exists():
        shutil.rmtree(out)
    for sub in ("data/batches", "outbox", "runs", "work"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    os.environ.update(BB_DATA_DIR=str(out / "data"), BB_MAIL_OUTBOX=str(out / "outbox"),
                      BB_RUNS_DIR=str(out / "runs"), BB_WORK_DIR=str(out / "work"))
    from agents import producer  # after env is set
    start = date.fromisoformat(a.start)
    timings = []
    for k in range(a.days):
        day = (start + timedelta(days=k)).isoformat()
        gen_time = f"{(start + timedelta(days=k - 1)).isoformat()}T16:00:00Z"
        os.environ["BB_NOW"] = gen_time
        t0 = time.time()
        b = producer.job_generate(day, dry=True, preset=a.preset)
        timings.append(round(time.time() - t0))
        print(f"[{day}] batch {b['batch_id']} in {timings[-1]}s: " +
              " | ".join(f"{v['format']}/{v['theme']}" for v in b["videos"]), flush=True)
        # simulated owner replies before the deadline
        os.environ["BB_NOW"] = f"{(start + timedelta(days=k - 1)).isoformat()}T18:00:00Z"
        if k == 2:
            replies = {b["batch_id"]: ["REJECT 2 too similar to yesterday\nAPPROVE 1 3"]}
        elif k == 4:
            replies = {b["batch_id"]: ["REGEN 3\nAPPROVE 1 2"]}
        else:
            replies = {b["batch_id"]: ["APPROVE"]}
        producer.job_poll(dry_replies=replies)
        if k in (2, 4):  # approve the replacement in a second reply
            os.environ["BB_NOW"] = f"{(start + timedelta(days=k - 1)).isoformat()}T20:00:00Z"
            replies[b["batch_id"]].append("APPROVE")
            producer.job_poll(dry_replies=replies)
        os.environ["BB_NOW"] = f"{(start + timedelta(days=k - 1)).isoformat()}T23:45:00Z"
        producer.job_poll(dry_replies=replies)
    os.environ.pop("BB_NOW", None)
    rep = acceptance(out)
    rep["generate_seconds"] = timings
    (out / "acceptance.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k != "videos"}, indent=1))


def acceptance(out: Path) -> dict:
    from agents.contracts import read_jsonl
    batches = [json.loads(p.read_text()) for p in sorted((out / "data/batches").glob("*.json"))]
    vids = [v for b in batches for v in b["videos"]]
    levels = read_jsonl(out / "data/levels.jsonl")
    mel = read_jsonl(out / "data/melodies.jsonl")
    titles = read_jsonl(out / "data/titles.jsonl")
    fps = [l["fingerprint"] for l in levels]
    finals = [v for v in vids if v["status"] != "replaced"]
    return {
        "videos_made": len(vids),
        "videos_final": len(finals),
        "fingerprint_collisions": len(fps) - len(set(fps)),
        "all_qa_passed": all(all(v["qa"].values()) for v in vids),
        "distinct_melodies": len({m["fp"] for m in mel}),
        "distinct_titles": len({t["title"].lower() for t in titles}),
        "formats_used": sorted({v["format"] for v in finals}),
        "themes_used": sorted({v["theme"] for v in finals}),
        "statuses": {s: sum(1 for v in vids if v["status"] == s) for s in {v["status"] for v in vids}},
        "durations": [v["duration"] for v in vids],
        "lufs": [v["lufs"] for v in vids],
        "true_peaks": [v["true_peak"] for v in vids],
        "pass": {
            "21_videos": len(finals) >= 21,
            "zero_collisions": len(fps) == len(set(fps)),
            "qa_all_pass": all(all(v["qa"].values()) for v in vids),
            "21_distinct_melodies": len({m["fp"] for m in mel}) >= 21,
            "6_formats": len({v["format"] for v in finals}) >= 6,
            "6_themes": len({v["theme"] for v in finals}) >= 6,
        },
        "videos": [{k: v[k] for k in ("video_id", "status", "format", "theme", "title", "duration", "mp4")} for v in vids],
    }


if __name__ == "__main__":
    main()
