"""Analyst: pulls metrics for posts older than 48 h, updates format/theme/slot weights
(a multi-armed bandit) and emails a weekly summary on Mondays. Slots move at most once a week."""
from __future__ import annotations

import json
import math
import os
from datetime import datetime, timedelta, timezone

import requests

from agents import trial
from agents.contracts import append_jsonl, config, data_dir, load_lib, read_jsonl

NAME = "analyst"
INPUT = {"now": "?str", "send_summary": "?bool"}
OUTPUT = {"updated_posts": "int", "weights": "dict", "slots_utc": "list", "summary_sent": "bool"}

YT_ANALYTICS = "https://youtubeanalytics.googleapis.com/v2/reports"


def _iso(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def yt_metrics(video_id: str, tok: str) -> dict:
    out = {}
    r = requests.get("https://www.googleapis.com/youtube/v3/videos", params={"part": "statistics,contentDetails",
                     "id": video_id}, headers={"Authorization": f"Bearer {tok}"}, timeout=60)
    items = r.json().get("items", []) if r.status_code == 200 else []
    if items:
        st = items[0]["statistics"]
        out.update(views=int(st.get("viewCount", 0)), likes=int(st.get("likeCount", 0)),
                   comments=int(st.get("commentCount", 0)))
    end = datetime.now(timezone.utc).date().isoformat()
    r = requests.get(YT_ANALYTICS, params={"ids": "channel==MINE", "startDate": "2020-01-01", "endDate": end,
                                           "metrics": "averageViewDuration,averageViewPercentage",
                                           "filters": f"video=={video_id}"},
                     headers={"Authorization": f"Bearer {tok}"}, timeout=60)
    if r.status_code == 200 and r.json().get("rows"):
        avd, avp = r.json()["rows"][0][:2]
        out.update(avg_view_s=float(avd), avg_view_pct=float(avp) / 100)
    return out


def yt_retention(video_id: str, tok: str) -> list:
    """[[position 0..1, share still watching, score vs videos of similar length 0..1], ...]"""
    r = requests.get(YT_ANALYTICS, params={"ids": "channel==MINE", "startDate": "2020-01-01",
                                           "endDate": datetime.now(timezone.utc).date().isoformat(),
                                           "dimensions": "elapsedVideoTimeRatio",
                                           "metrics": "audienceWatchRatio,relativeRetentionPerformance",
                                           "filters": f"video=={video_id}"},
                     headers={"Authorization": f"Bearer {tok}"}, timeout=60)
    return (r.json().get("rows") or []) if r.status_code == 200 else []


def update_retention(posts: list[dict], now: datetime) -> dict:
    """Keep the newest retention curve per YouTube clip in data/retention.json (frozen after 7 days)."""
    p = data_dir() / "retention.json"
    store = json.loads(p.read_text()) if p.exists() else {}
    tok = None
    for post in posts:
        if post.get("test") or post["platform"] != "youtube" or store.get(post["video_id"], {}).get("final"):
            continue
        age = now - _iso(post.get("publish_at") or post["slot_utc"] or post["recorded_at"])
        if age < timedelta(hours=48):
            continue
        try:
            if tok is None:
                from agents.publisher import yt_token
                tok = yt_token()
            curve = yt_retention(post["post_id"], tok)
        except Exception:  # best effort, like the other metrics
            continue
        if curve:
            store[post["video_id"]] = {"post_id": post["post_id"], "fetched": now.isoformat(),
                                       "final": age > timedelta(days=7), "curve": curve}
    if store:
        p.write_text(json.dumps(store))
    return store


def fb_metrics(video_id: str, tok: str) -> dict:
    out = {}
    base = f"https://graph.facebook.com/{config()['graph_api_version']}"
    r = requests.get(f"{base}/{video_id}/video_insights", params={"access_token": tok}, timeout=60)
    if r.status_code == 200:
        for m in r.json().get("data", []):
            name, vals = m.get("name"), m.get("values", [{}])
            val = vals[0].get("value") if vals else None
            if name in ("blue_reels_play_count", "fb_reels_total_plays"):
                out["views"] = int(val or 0)
            elif name == "post_video_avg_time_watched":
                out["avg_view_s"] = float(val or 0) / 1000
            elif name == "post_video_social_actions" and isinstance(val, dict):
                out["engagements"] = sum(int(x) for x in val.values())
            elif name == "post_video_likes_by_reaction_type" and isinstance(val, dict):
                out["likes"] = sum(int(x) for x in val.values())
    return out


def reward(m: dict, duration: float = 57.0) -> float | None:
    """0..1 score: retention matters most, then engagement, then reach (log views)."""
    if not m or not m.get("views"):
        return None
    pct = m.get("avg_view_pct")
    if pct is None and m.get("avg_view_s") is not None:
        pct = m["avg_view_s"] / duration
    pct = min(1.5, pct or 0.0)
    eng = (m.get("likes", 0) + 3 * m.get("comments", 0) + m.get("engagements", 0)) / max(1, m["views"])
    reach = min(1.0, math.log10(1 + m["views"]) / 5)
    return round(0.6 * min(1.0, pct) + 0.25 * min(1.0, eng * 10) + 0.15 * reach, 4)


def bandit(rows: list[dict], key: str, arms: list[str], prior: float = 0.5, prior_n: float = 2.0) -> dict:
    """Posterior-mean weights (Bayesian average) turned into sampling weights."""
    stats = {a: [prior * prior_n, prior_n] for a in arms}
    for r in rows:
        a = r.get(key)
        if a in stats and r.get("reward") is not None:
            stats[a][0] += r["reward"]
            stats[a][1] += 1
    means = {a: s / n for a, (s, n) in stats.items()}
    mu = sum(means.values()) / len(means)
    return {a: round(math.exp(4 * (m - mu)), 4) for a, m in means.items()}


def choose_slots(weights: dict, current: list[str], explore: float, rng_seed: int) -> list[str]:
    import random
    rng = random.Random(rng_seed)
    ranked = sorted(weights, key=lambda s: -weights[s])
    chosen: list[str] = []

    def ok(s):
        h = int(s[:2])
        return all(min(abs(h - int(c[:2])), 24 - abs(h - int(c[:2]))) >= 4 for c in chosen)
    for s in ranked:
        if len(chosen) == 2:
            break
        if ok(s):
            chosen.append(s)
    pool = [s for s in weights if ok(s) and s not in chosen]
    if pool:
        chosen.append(rng.choice(pool) if rng.random() < explore else max(pool, key=lambda s: weights[s]))
    while len(chosen) < 3:
        chosen.append(current[len(chosen)])
    return sorted(chosen)


def current_schedule() -> dict:
    if config().get("slots_locked"):  # owner-chosen slots: never moved automatically
        return {"slots_utc": config()["slots_utc"], "changed_on": None, "locked": True}
    p = data_dir() / "schedule.json"
    if p.exists():
        return json.loads(p.read_text())
    return {"slots_utc": config()["slots_utc"], "changed_on": None}


def run(inp: dict) -> dict:
    now = _iso(inp["now"]) if inp.get("now") else datetime.now(timezone.utc)
    posts = read_jsonl(data_dir() / "posts.jsonl")
    metrics_rows = read_jsonl(data_dir() / "metrics.jsonl")
    have = {(m["platform"], m["post_id"]) for m in metrics_rows if m.get("final")}
    updated = 0
    yt_tok = None
    for p in posts:
        if p.get("test") or (p["platform"], p["post_id"]) in have:
            continue
        t = _iso(p.get("publish_at") or p["slot_utc"] or p["recorded_at"])
        age = now - t
        if age < timedelta(hours=48):
            continue
        try:
            if p["platform"] == "youtube":
                if yt_tok is None:
                    from agents.publisher import yt_token
                    yt_tok = yt_token()
                m = yt_metrics(p["post_id"], yt_tok)
            else:
                m = fb_metrics(p["post_id"], os.environ.get("FB_PAGE_TOKEN", ""))
        except Exception as e:  # metrics are best effort
            m = {"error": type(e).__name__}
        row = {"platform": p["platform"], "post_id": p["post_id"], "video_id": p["video_id"], "format": p.get("format"),
               "theme": p.get("theme"), "slot": p.get("slot"), "metrics": m, "reward": reward(m),
               "fetched": now.isoformat(), "final": age > timedelta(days=7)}
        append_jsonl(data_dir() / "metrics.jsonl", row)
        updated += 1
    rows = read_jsonl(data_dir() / "metrics.jsonl")
    latest = {}
    for r in rows:
        latest[(r["platform"], r["post_id"])] = r
    rows = list(latest.values())
    retention = update_retention(posts, now)
    arms = trial.arms_by_video()
    all_rows = rows
    # a 30 s clip gets a higher watched % just by being short: keep it out of the format/theme weights
    rows = [r for r in rows if arms.get(r["video_id"]) != "short"]
    cfg = config()
    w = {"formats": bandit(rows, "format", list(load_lib("formats.json"))),
         "themes": bandit(rows, "theme", list(load_lib("themes.json"))),
         "slots": bandit(rows, "slot", cfg["slot_candidates_utc"]),
         "updated": now.isoformat(), "samples": len([r for r in rows if r.get("reward") is not None])}
    (data_dir() / "weights.json").write_text(json.dumps(w, indent=1))
    sched = current_schedule()
    is_monday = now.weekday() == 0
    if is_monday and not sched.get("locked") and w["samples"] >= 12 and sched.get("changed_on") != now.date().isoformat():
        new = choose_slots(w["slots"], sched["slots_utc"], cfg.get("exploration", 0.2), int(now.strftime("%Y%m%d")))
        if new != sched["slots_utc"]:
            sched = {"slots_utc": new, "changed_on": now.date().isoformat(), "previous": sched["slots_utc"]}
            (data_dir() / "schedule.json").write_text(json.dumps(sched, indent=1))
    sent = False
    if is_monday and inp.get("send_summary", True):
        sent = weekly_summary(all_rows, w, sched, now, trial.compare(all_rows, retention, arms))
    return {"updated_posts": updated, "weights": w, "slots_utc": sched["slots_utc"], "summary_sent": sent}


def weekly_summary(rows, w, sched, now, trial_result: dict | None = None) -> bool:
    from agents.mailer import can_email, send
    week = [r for r in rows if _iso(r["fetched"]) > now - timedelta(days=8)]
    top = sorted([r for r in week if r.get("reward") is not None], key=lambda r: -r["reward"])[:5]
    views = sum(r["metrics"].get("views", 0) for r in week)
    lines = [f"Posts measured this week: {len(week)}", f"Total views (measured posts): {views:,}",
             f"Slots (UTC): {', '.join(sched['slots_utc'])}" + (f" (changed on {sched['changed_on']})" if sched.get("changed_on") else ""),
             "", "Top posts:"]
    lines += [f"  {r['platform']:8} {r['video_id']}  score {r['reward']:.2f}  views {r['metrics'].get('views', 0):,}" for r in top]
    best_f = sorted(w["formats"].items(), key=lambda kv: -kv[1])[:3]
    best_t = sorted(w["themes"].items(), key=lambda kv: -kv[1])[:3]
    lines += ["", "Strongest formats: " + ", ".join(f for f, _ in best_f), "Strongest themes: " + ", ".join(t for t, _ in best_t)]
    if trial_result and any(a["clips"] for a in trial_result.values()):
        lines += ["", "Short clip trial (YouTube averages):"]
        lines += [f"  {arm:8} {a['clips']} clips  views {a['views']}  watched {a['avg_view_s']}s ({a['avg_view_pct']})"
                  f"  vs similar length {a['relative']}" for arm, a in trial_result.items()]
    text = "\n".join(lines)
    if not (can_email() or os.environ.get("BB_MAIL_OUTBOX")):
        return False
    send(f"[Bounce Breakout] Weekly summary {now.date().isoformat()}", f"<pre>{text}</pre>", text)
    return True
