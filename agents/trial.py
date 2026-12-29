"""Clip-length trial: for a fixed number of days, 2 of the 3 daily clips are "short" (about 30 s)
and 1 is a normal-length control. The control moves to another slot every day.

Settings live in config.json under "trial"; remove that key (or let the days run out) to stop."""
from __future__ import annotations

import json
from datetime import date

from agents.contracts import config, data_dir


def settings() -> dict | None:
    return config().get("trial")


def day_index(day: str, tr: dict | None = None) -> int | None:
    """0-based trial day, or None when `day` is outside the trial."""
    tr = tr or settings()
    if not tr:
        return None
    d = (date.fromisoformat(day) - date.fromisoformat(tr["start"])).days
    return d if 0 <= d < tr["days"] else None


def plan(day: str, tr: dict | None = None) -> list[dict] | None:
    """[{arm, format}] per slot. Both arms draw from the same formats, so only the length/pacing differs."""
    tr = tr or settings()
    d = day_index(day, tr)
    if d is None:
        return None
    fs = tr["formats"]
    control_slot = (2 + d) % 3
    out, k = [], 1
    for slot in range(3):
        if slot == control_slot:
            out.append({"arm": "control", "format": fs[d % len(fs)]})
        else:
            out.append({"arm": "short", "format": fs[(d + k) % len(fs)]})
            k += 1
    return out


def arms_by_video() -> dict:
    """video_id -> "short" | "control" for every clip made for the trial."""
    out = {}
    d = data_dir() / "batches"
    for p in sorted(d.glob("*.json")) if d.exists() else []:
        for v in json.loads(p.read_text())["videos"]:
            if v.get("trial_arm"):
                out[v["video_id"]] = v["trial_arm"]
    return out


def compare(rows: list[dict], retention: dict, arms: dict) -> dict:
    """Average per arm over the YouTube clips measured so far. `relative` is YouTube's 0..1 score against
    videos of similar length (0.5 = typical), so it is fair between 30 s and 57 s clips; plain % is not."""
    mean = lambda xs: round(sum(xs) / len(xs), 3) if xs else None
    out = {}
    for arm in ("short", "control"):
        rs = [r for r in rows if r["platform"] == "youtube" and arms.get(r["video_id"]) == arm
              and r["metrics"].get("views")]
        rel = []
        for r in rs:
            xs = [p[2] for p in retention.get(r["video_id"], {}).get("curve", []) if p[2] is not None]
            if xs:
                rel.append(sum(xs) / len(xs))
        out[arm] = {"clips": len(rs), "views": mean([r["metrics"]["views"] for r in rs]),
                    "avg_view_s": mean([r["metrics"]["avg_view_s"] for r in rs if r["metrics"].get("avg_view_s")]),
                    "avg_view_pct": mean([r["metrics"]["avg_view_pct"] for r in rs if r["metrics"].get("avg_view_pct")]),
                    "relative": mean(rel)}
    return out
