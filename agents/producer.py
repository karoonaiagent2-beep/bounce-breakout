"""Producer: runs the schedule, calls every agent in order through its contract, retries a
failed step once, logs each step to runs/DATE.json and emails the owner on failure.

CLI:
  python -m agents.producer generate [--date YYYY-MM-DD]     # 20:00 UTC (03:00 Bangkok): make today's batch; email at 00:30 UTC (07:30 Bangkok)
  python -m agents.producer poll                              # every 15 min: read replies, schedule / regenerate
  python -m agents.producer publish [--slot HH:MM]            # at each slot: post the approved Reel
  python -m agents.producer guard                             # kill switch sweep (PAUSE -> unschedule YouTube)
  python -m agents.producer analyst                           # 06:00 UTC daily
  python -m agents.producer check-secrets                     # fail loudly (and email) if a secret is missing
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import html
import json
import os
import shutil
import sys
import time
import traceback
from datetime import date, datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import requests

from agents import (analyst, art_director, composer, copywriter, format_planner, level_designer, mailer,
                    physics_engineer, publisher, qa_inspector, renderer, trial)
from agents.contracts import ROOT, ContractError, append_jsonl, config, data_dir, read_jsonl, validate

ALL_SECRETS = ["YT_CLIENT_ID", "YT_CLIENT_SECRET", "YT_REFRESH_TOKEN", "FB_PAGE_ID", "FB_PAGE_TOKEN",
               "GMAIL_ADDRESS", "GMAIL_APP_PASSWORD", "OWNER_EMAIL"]
BKK = ZoneInfo("Asia/Bangkok")
WORK = Path(os.environ.get("BB_WORK_DIR", ROOT / "work"))


def utcnow() -> datetime:
    if os.environ.get("BB_NOW"):
        return datetime.fromisoformat(os.environ["BB_NOW"].replace("Z", "+00:00"))
    return datetime.now(timezone.utc)


# ------------------------------------------------------------------ logging + steps
class RunLog:
    def __init__(self, day: str, kind: str):
        self.path = Path(os.environ.get("BB_RUNS_DIR", ROOT / "runs")) / f"{day}.json"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.doc = json.loads(self.path.read_text()) if self.path.exists() else {"date": day, "runs": []}
        self.run = {"kind": kind, "started": utcnow().isoformat(), "steps": []}
        self.doc["runs"].append(self.run)
        self.save()

    def add(self, entry: dict):
        self.run["steps"].append(entry)
        self.save()

    def finish(self, status: str, **extra):
        self.run.update(status=status, finished=utcnow().isoformat(), **extra)
        self.save()

    def save(self):
        self.path.write_text(json.dumps(self.doc, indent=1, default=str))


def _summary(obj, depth=0):
    if isinstance(obj, dict):
        return {k: _summary(v, depth + 1) for k, v in obj.items() if k not in ("bounce_notes", "frames", "grams")}
    if isinstance(obj, list):
        return obj[:12] + ([f"... {len(obj) - 12} more"] if len(obj) > 12 else []) if depth < 3 else f"[{len(obj)} items]"
    return obj


def step(log: RunLog, agent, inp: dict, label: str = "", retries: int = 1) -> dict:
    """Validate -> run -> validate, retry once, log everything."""
    name = agent.NAME + (f"[{label}]" if label else "")
    last = None
    for attempt in range(retries + 1):
        t0 = time.time()
        try:
            validate(inp, agent.INPUT, f"{name} input")
            out = agent.run(inp)
            validate(out, agent.OUTPUT, f"{name} output")
            log.add({"agent": name, "attempt": attempt + 1, "status": "ok", "seconds": round(time.time() - t0, 1),
                     "input": _summary(inp), "output": _summary(out)})
            return out
        except Exception as e:  # noqa: BLE001 - every failure is logged and retried once
            last = e
            log.add({"agent": name, "attempt": attempt + 1, "status": "error", "seconds": round(time.time() - t0, 1),
                     "error": f"{type(e).__name__}: {e}"[:800]})
    raise RuntimeError(f"{name} failed after {retries + 1} attempts: {last}") from last


def notify_failure(kind: str, err: BaseException):
    text = f"The '{kind}' job failed at {utcnow().isoformat()}.\n\n{type(err).__name__}: {err}\n\n" \
           f"{''.join(traceback.format_exception(err))[-3000:]}\n\nSee runs/ in the repo and the Actions log. " \
           f"RUNBOOK.md explains how to fix and re-run."
    if mailer.can_email() or os.environ.get("BB_MAIL_OUTBOX"):
        try:
            mailer.send(f"[Bounce Breakout] FAILED: {kind}", f"<pre>{html.escape(text)}</pre>", text)
        except Exception as e2:  # noqa: BLE001
            print(f"could not send failure email: {type(e2).__name__}", file=sys.stderr)


# ------------------------------------------------------------------ schedule helpers
def slots_for(day: str) -> list[str]:
    sched = analyst.current_schedule()
    return [f"{day}T{s}:00Z" for s in sched["slots_utc"]]


def default_batch_day(now: datetime) -> str:
    """The Bangkok date whose slots are still ahead: generate runs 03:00 Bangkok for that same day."""
    local = now.astimezone(BKK)
    last = max(slots_for(local.date().isoformat()))
    if now >= datetime.fromisoformat(last.replace("Z", "+00:00")):
        local += timedelta(days=1)
    return local.date().isoformat()


def email_time(day: str) -> str:
    """Approval email time for a batch: approval_email_utc on the slots' UTC date (07:30 Bangkok)."""
    return f"{day}T{config()['approval_email_utc']}:00Z"


def send_pending_approval(batch: dict) -> bool:
    if batch.get("email_sent", True):
        return False
    if utcnow() < datetime.fromisoformat(batch["email_at_utc"].replace("Z", "+00:00")):
        return False
    approval_email(batch, [v for v in batch["videos"] if v["status"] != "replaced"])
    batch["email_sent"] = True
    batch["log"].append({"t": utcnow().isoformat(), "event": "approval email sent"})
    save_batch(batch)
    return True


def bkk(iso: str) -> str:
    return datetime.fromisoformat(iso.replace("Z", "+00:00")).astimezone(BKK).strftime("%Y-%m-%d %H:%M")


def batch_path(batch_id: str) -> Path:
    return data_dir() / "batches" / f"{batch_id}.json"


def save_batch(b: dict):
    p = batch_path(b["batch_id"])
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(b, indent=1))


def load_batches(status: str | None = None) -> list[dict]:
    d = data_dir() / "batches"
    out = [json.loads(p.read_text()) for p in sorted(d.glob("*.json"))] if d.exists() else []
    return [b for b in out if status is None or b["status"] == status]


def half_made(batch: dict) -> bool:
    """True for a batch whose generate run died before every clip had a preview. It is safe to make again."""
    return batch["status"] == "making" or (batch["status"] == "awaiting" and not batch.get("email_sent", True)
                                           and any(not v.get("preview_url") for v in batch["videos"]))


# ------------------------------------------------------------------ one video
def format_order(fmt: str, avoid: list, arm: str | None) -> list[str]:
    """The format to use on each attempt. Short clips get more attempts: about half of the short designs
    have no seed that meets the pacing rules. After four misses the format changes."""
    if arm == "short":
        spare = [f for f in trial.settings().get("formats", []) if f != fmt and f not in avoid][:1]
        return [fmt] * 4 + (spare or [fmt]) * 4 + [fmt] * 4
    spare = [f for f in ("classic", "countdown", "gravity_flip", "shrinking_arena", "named_stages")
             if f not in avoid and f != fmt][:1]
    return [fmt] * 4 + (spare or [fmt]) * 2


def make_video(log: RunLog, day: str, slot_index: int, slot_utc: str, number: int, fmt: str, seed: int,
               used_themes: list, batch_id: str, version: str = "", avoid_formats: list | None = None,
               preset: str = "medium", arm: str | None = None) -> dict:
    vid = f"{day.replace('-', '')}-{number}{version}"
    out_dir = WORK / batch_id
    weights = format_planner.load_weights()
    last_err = None
    for attempt, next_fmt in enumerate(format_order(fmt, avoid_formats or [], arm)):
        s = seed + attempt * 7777
        if next_fmt != fmt:
            log.add({"agent": "producer", "note": f"{vid}: switching format {fmt} -> {next_fmt}"})
            fmt = next_fmt
        try:
            d = step(log, level_designer, {"date": day, "format": fmt, "seed": s, "attempt": attempt,
                                         "pace": "short" if arm == "short" else None}, vid)
            p = step(log, physics_engineer, {"level": d["level"], "base_seed": s * 1000, "max_tries": 3000}, vid,
                     retries=0)
            if not p["ok"]:
                log.add({"agent": "producer", "note": f"{vid}: no seed in 3000 tries -> back to Level Designer"})
                last_err = RuntimeError(f"no seed in 3000 tries ({fmt})")
                continue
            a = step(log, art_director, {"date": day, "slot_index": slot_index, "level": d["level"], "physics": p,
                                         "seed": s, "used_today": used_themes, "weights": weights.get("themes")}, vid)
            c = step(log, composer, {"seed": s, "out_wav": str(out_dir / f"{vid}.wav"), "total_s": p["total_s"],
                                     "final_t": p["final_t"], "bounces": p["bounce_notes"], "escapes": p["events"]}, vid)
            r = step(log, renderer, {"level": d["level"], "seed": p["seed"], "physics": p, "art": a["art"],
                                     "wav": c["wav"], "out_mp4": str(out_dir / f"{vid}.mp4"), "preset": preset}, vid)
            q = step(log, qa_inspector, {"mp4": r["mp4"], "physics": p, "level": d["level"],
                                         "fingerprint": d["fingerprint"], "render": r,
                                         "contact_sheet": str(out_dir / f"{vid}_sheet.jpg")}, vid)
            if not q["passed"]:
                failed = [k for k, ok in q["checks"].items() if not ok]
                log.add({"agent": "producer", "note": f"{vid}: QA failed {failed}; regenerating"})
                last_err = RuntimeError(f"QA failed: {failed}")
                continue
            cw = step(log, copywriter, {"level": d["level"], "physics": p, "art": a["art"], "seed": s,
                                        "number": len(read_jsonl(data_dir() / "titles.jsonl")) + 1}, vid)
            # registries: never reuse a level, melody or title, even if the owner rejects the video later
            level_designer.register(d["level"], d["fingerprint"], d["features"], day, vid, p["seed"])
            composer.register(c["song"], c["melody_fp"], vid, day)
            copywriter.register(cw["title"], vid, day)
            append_jsonl(data_dir() / "history.jsonl", {"date": day, "slot": slot_index, "video_id": vid,
                                                        "theme": a["theme"], "format": fmt, "hook": a["art"]["hook"],
                                                        "palette": a["art"]["palette_index"],
                                                        "timbre": c["song"]["timbre"], "mode": c["song"]["mode"]})
            try:
                Path(c["wav"]).unlink()
            except OSError:
                pass
            return {
                "video_id": vid, "batch_id": batch_id, "number": number, "slot_index": slot_index,
                "slot_utc": slot_utc, "slot_hhmm": slot_utc[11:16], "slot_bkk": bkk(slot_utc),
                "format": fmt, "format_name": json.loads((ROOT / "libraries/formats.json").read_text())[fmt]["name"],
                "mechanics": d["mechanics"], "theme": a["theme"], "rings": len(d["level"]["rings"]),
                "title": cw["title"], "description": cw["description"], "hashtags_youtube": cw["hashtags_youtube"],
                "hashtags_facebook": cw["hashtags_facebook"], "pinned_comment": cw["pinned_comment"],
                "hook": a["art"]["hook"], "duration": q["metrics"]["duration"], "lufs": q["metrics"]["lufs"],
                "true_peak": q["metrics"]["true_peak"], "final_escape_s": p["final_t"], "bounces": p["bounces"],
                "fingerprint": d["fingerprint"], "melody_fp": c["melody_fp"], "melody": c["song"]["melody"][:16],
                "music": {k: c["song"][k] for k in ("mode", "tempo", "timbre", "root")},
                "seed": p["seed"], "seed_tries": p["tries"], "mp4": r["mp4"], "contact_sheet": q["contact_sheet"],
                "qa": q["checks"], "status": "pending", "preview_url": None,
                **({"trial_arm": arm} if arm else {}),
            }
        except Exception as e:  # noqa: BLE001
            last_err = e
            log.add({"agent": "producer", "note": f"{vid}: attempt {attempt + 1} failed: {e}"[:600]})
    raise RuntimeError(f"could not make video {vid}: {last_err}")


# ------------------------------------------------------------------ previews (GitHub release assets)
def gh_headers():
    return {"Authorization": f"Bearer {os.environ['GITHUB_TOKEN']}", "Accept": "application/vnd.github+json"}


def upload_previews(batch: dict, videos: list[dict]):
    repo, tok = os.environ.get("GITHUB_REPOSITORY"), os.environ.get("GITHUB_TOKEN")
    if not (repo and tok):
        for v in videos:
            v["preview_url"] = f"file://{v['mp4']}"
        return
    tag = f"batch-{batch['batch_id']}"
    r = requests.get(f"https://api.github.com/repos/{repo}/releases/tags/{tag}", headers=gh_headers(), timeout=60)
    if r.status_code == 200:
        rel = r.json()
    else:
        rel = requests.post(f"https://api.github.com/repos/{repo}/releases", headers=gh_headers(), timeout=60,
                            json={"tag_name": tag, "name": f"Preview batch {batch['batch_id']} ({batch['date']})",
                                  "prerelease": True, "body": "Preview files for the approval email. Auto-deleted."}).json()
    for v in videos:
        name = Path(v["mp4"]).name
        with open(v["mp4"], "rb") as f:
            up = requests.post(f"https://uploads.github.com/repos/{repo}/releases/{rel['id']}/assets",
                               params={"name": name}, data=f, timeout=600,
                               headers={**gh_headers(), "Content-Type": "video/mp4"})
        if up.status_code not in (200, 201):
            raise RuntimeError(f"preview upload failed for {name} (HTTP {up.status_code})")
        v["preview_url"] = up.json()["browser_download_url"]


def ensure_local(v: dict) -> dict:
    p = Path(v["mp4"])
    if p.exists():
        return v
    url = v.get("preview_url")
    if not url or url.startswith("file://"):
        raise RuntimeError(f"video file for {v['video_id']} is missing")
    p.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=600) as r:
        r.raise_for_status()
        with open(p, "wb") as f:
            shutil.copyfileobj(r.raw, f)
    return v


FINAL = ("posted", "skipped", "replaced")


def _release(tag: str) -> dict | None:
    repo = os.environ.get("GITHUB_REPOSITORY")
    r = requests.get(f"https://api.github.com/repos/{repo}/releases/tags/{tag}", headers=gh_headers(), timeout=60)
    return r.json() if r.status_code == 200 else None


def delete_stored_copies(batch: dict, log: "RunLog | None" = None) -> int:
    """Free storage once a clip is live on BOTH YouTube and Facebook: delete its preview MP4
    (GitHub release asset) and the runner's local copy. Small metadata (registry, fingerprints,
    post IDs) stays in data/. When every clip of the batch is final, the whole release goes."""
    repo, tok = os.environ.get("GITHUB_REPOSITORY"), os.environ.get("GITHUB_TOKEN")
    n = 0
    done = [v for v in batch["videos"]
            if not v.get("storage_freed") and (
                (v["status"] == "posted" and v.get("youtube_id") and v.get("facebook_id"))
                or v["status"] in ("skipped", "replaced"))]
    if not done:
        return 0
    for v in done:  # local copy on this runner
        for key in ("mp4",):
            try:
                Path(v[key]).unlink(missing_ok=True)
            except OSError:
                pass
    if repo and tok:
        tag = f"batch-{batch['batch_id']}"
        rel = _release(tag)
        if rel:
            names = {Path(v["mp4"]).name for v in done}
            for a in rel.get("assets", []):
                if a["name"] in names:
                    r = requests.delete(f"https://api.github.com/repos/{repo}/releases/assets/{a['id']}",
                                        headers=gh_headers(), timeout=60)
                    if r.status_code not in (204, 404):
                        if log:
                            log.add({"agent": "producer", "note": f"could not delete {a['name']} (HTTP {r.status_code})"})
                        continue
                    n += 1
            if all(v["status"] in FINAL for v in batch["videos"]):
                requests.delete(f"https://api.github.com/repos/{repo}/releases/{rel['id']}", headers=gh_headers(), timeout=60)
                requests.delete(f"https://api.github.com/repos/{repo}/git/refs/tags/{tag}", headers=gh_headers(), timeout=60)
    for v in done:
        v["storage_freed"] = utcnow().isoformat()
        v["preview_url"] = None
    if log:
        log.add({"agent": "producer", "note": f"{batch['batch_id']}: freed storage for {len(done)} clip(s)"})
    return n


def cleanup_releases(keep_days: int = 10):
    repo, tok = os.environ.get("GITHUB_REPOSITORY"), os.environ.get("GITHUB_TOKEN")
    if not (repo and tok):
        return 0
    n = 0
    rels = requests.get(f"https://api.github.com/repos/{repo}/releases?per_page=100", headers=gh_headers(), timeout=60).json()
    for rel in rels if isinstance(rels, list) else []:
        if not rel["tag_name"].startswith("batch-"):
            continue
        made = datetime.fromisoformat(rel["created_at"].replace("Z", "+00:00"))
        if utcnow() - made > timedelta(days=keep_days):
            requests.delete(f"https://api.github.com/repos/{repo}/releases/{rel['id']}", headers=gh_headers(), timeout=60)
            requests.delete(f"https://api.github.com/repos/{repo}/git/refs/tags/{rel['tag_name']}", headers=gh_headers(), timeout=60)
            n += 1
    return n


# ------------------------------------------------------------------ approval email
def ensure_sheet(v: dict) -> None:
    """The contact sheet is made on the generate runner; a later run (07:30 email, replacements)
    rebuilds it from the preview MP4."""
    if Path(v["contact_sheet"]).exists():
        return
    ensure_local(v)
    qa_inspector.contact_sheet(v["mp4"], float(v["duration"]), v["contact_sheet"])


def approval_email(batch: dict, videos: list[dict], replacement: bool = False):
    day = batch["date"]
    for v in videos:
        ensure_sheet(v)
    subj = f"[Bounce Breakout] Approve 3 videos for {day} #{batch['batch_id']}" if not replacement else \
        f"[Bounce Breakout] Approve replacement video{'s' if len(videos) > 1 else ''} " \
        f"{' '.join(str(v['number']) for v in videos)} for {day} #{batch['batch_id']}"
    rows_h, rows_t, inline = [], [], {}
    for v in videos:
        cid = f"sheet{v['number']}{v['video_id'][-1]}"
        inline[cid] = v["contact_sheet"]
        mech = ", ".join(m.replace("_", " ") for m in v["mechanics"])
        rows_h.append(f"""
<tr><td style="padding:14px 0;border-top:1px solid #ddd">
<h3 style="margin:0 0 6px">#{v['number']} &middot; {html.escape(v['title'])}</h3>
<div>Format: <b>{html.escape(v['format_name'])}</b> &middot; Mechanics: {html.escape(mech)} &middot; Theme: {html.escape(v['theme'])}</div>
<div>Duration: {v['duration']:.1f}s &middot; Rings: {v['rings']} &middot; Final escape: {v['final_escape_s']:.1f}s &middot; Bounces: {v['bounces']:,}</div>
<div>Slot: <b>{v['slot_utc'][:16].replace('T', ' ')} UTC</b> = <b>{v['slot_bkk']} Bangkok</b></div>
<div style="margin:8px 0"><img src="cid:{cid}" width="560" alt="contact sheet #{v['number']}"></div>
<div><a href="{html.escape(v['preview_url'] or '')}">Watch preview MP4</a></div>
<div style="color:#555;font-size:13px;margin-top:4px">{html.escape(v['description']).replace(chr(10), '<br>')}<br>{' '.join(v['hashtags_youtube'])}</div>
</td></tr>""")
        rows_t.append(f"#{v['number']} {v['title']}\n  Format: {v['format_name']} | Mechanics: {mech} | Theme: {v['theme']}\n"
                      f"  Duration: {v['duration']:.1f}s | Slot: {v['slot_utc'][:16]} UTC = {v['slot_bkk']} Bangkok\n"
                      f"  Preview: {v['preview_url']}\n")
    deadline = batch["deadline_utc"]
    howto = (f"Reply to this email (keep #{batch['batch_id']} in the subject) with one command per line:\n"
             f"  APPROVE          approve all\n  APPROVE 1 3      approve some\n"
             f"  REJECT 2 reason  drop #2 and make a replacement\n  REGEN 2          make a new #2\n"
             f"Deadline: {deadline[:16].replace('T', ' ')} UTC ({bkk(deadline)} Bangkok). No reply = nothing is posted.")
    html_body = f"""<div style="font-family:Arial,sans-serif;max-width:640px">
<h2>Bounce Breakout &middot; {'replacement for' if replacement else 'videos for'} {day}</h2>
<p>Batch <b>#{batch['batch_id']}</b>. All videos passed QA.</p>
<table width="100%">{''.join(rows_h)}</table>
<pre style="background:#f4f4f4;padding:12px">{html.escape(howto)}</pre></div>"""
    text = f"Bounce Breakout batch #{batch['batch_id']} for {day}\n\n" + "\n".join(rows_t) + "\n" + howto
    return mailer.send(subj, html_body, text, inline=inline)


# ------------------------------------------------------------------ jobs
def job_generate(day: str | None = None, dry: bool = False, preset: str = "medium", seed_salt: str = "") -> dict:
    now = utcnow()
    day = day or default_batch_day(now)
    log = RunLog(day, "generate")
    try:
        if not dry:
            check_secrets(["GMAIL_ADDRESS", "GMAIL_APP_PASSWORD", "OWNER_EMAIL"])
        existing = [b for b in load_batches() if b["date"] == day]
        if existing and not half_made(existing[0]) and not os.environ.get("BB_FORCE"):
            log.finish("skipped", reason=f"batch {existing[0]['batch_id']} already exists for {day}")
            return existing[0]
        h = hashlib.sha256(f"{day}{seed_salt}".encode()).hexdigest()
        batch_id = f"{day.replace('-', '')}{h[:4].upper()}"
        base_seed = int(h[:8], 16) % 10_000_000
        slots = slots_for(day)
        n = config()["videos_per_day"]
        plan = step(log, format_planner, {"date": day, "count": n, "seed": base_seed})
        tplan = trial.plan(day)
        if tplan:
            plan = {"formats": [x["format"] for x in tplan]}
            log.add({"agent": "producer", "note": f"trial day {trial.day_index(day) + 1}: {tplan}"})
        batch = {"batch_id": batch_id, "date": day, "created": now.isoformat(), "status": "making",
                 "email_at_utc": email_time(day), "email_sent": False,
                 "deadline_utc": f"{day}T{config()['approval_deadline_utc']}:00Z",
                 "videos": [], "processed_messages": [], "log": []}
        used_themes: list[str] = []
        for i, fmt in enumerate(plan["formats"]):
            args = (log, day, i, slots[i], i + 1, fmt, base_seed + 101 * (i + 1), used_themes, batch_id)
            kw = {"preset": preset, "avoid_formats": [f for f in plan["formats"] if f != fmt]
                  + [x["format"] for x in batch["videos"]]}
            arm = tplan[i]["arm"] if tplan else None
            try:
                v = make_video(*args, **kw, arm=arm)
            except RuntimeError as e:
                if arm != "short":
                    raise
                # one short clip that will not come together must not cost the day its posts
                log.add({"agent": "producer", "note": f"slot {i + 1}: {e}; making a normal clip outside the trial"[:600]})
                v = make_video(*args, **kw)
            used_themes.append(v["theme"])
            batch["videos"].append(v)
            save_batch(batch)
        if not dry:
            upload_previews(batch, batch["videos"])
        else:
            for v in batch["videos"]:
                v["preview_url"] = f"file://{v['mp4']}"
        batch["status"] = "awaiting"   # only now may the poll email it
        save_batch(batch)
        send_pending_approval(batch)   # waits for email_at_utc (07:30 Bangkok); poll sends it then
        log.finish("ok", batch_id=batch_id)
        return batch
    except Exception as e:
        log.finish("error", error=str(e)[:800])
        notify_failure("generate", e)
        raise


def apply_commands(batch: dict, cmds: list[dict], log: RunLog, dry: bool = False) -> list[dict]:
    """Returns replacement videos that need a new approval email."""
    replacements = []
    by_num = {v["number"]: v for v in batch["videos"] if v["status"] not in ("replaced",)}
    for c in cmds:
        for num in c["numbers"]:
            v = by_num.get(num)
            if not v or v["status"] in ("scheduled", "posted", "skipped"):
                continue
            if c["cmd"] == "APPROVE":
                v["status"] = "approved"
                v["approved_at"] = utcnow().isoformat()
                batch["log"].append({"t": utcnow().isoformat(), "event": f"#{num} approved"})
            else:
                v["status"] = "replaced"
                v["reject_reason"] = c.get("reason", "")
                batch["log"].append({"t": utcnow().isoformat(), "event": f"#{num} {c['cmd']} {c.get('reason', '')}"})
                versions = [x for x in batch["videos"] if x["number"] == num]
                ver = "bcdefghij"[len(versions) - 1]
                avoid = [x["format"] for x in batch["videos"] if x["status"] != "replaced"]
                fmts = [v["format"]] if v.get("trial_arm") else format_planner.run({"date": batch["date"], "count": 1, "seed": int(hashlib.sha256(f"{batch['batch_id']}{num}{ver}f".encode()).hexdigest()[:7], 16),
                                           "exclude": avoid + [v["format"]]})["formats"]
                used = [x["theme"] for x in batch["videos"] if x["status"] != "replaced"]
                nv = make_video(log, batch["date"], v["slot_index"], v["slot_utc"], num, fmts[0],
                                int(hashlib.sha256(f"{batch['batch_id']}{num}{ver}".encode()).hexdigest()[:7], 16),
                                used, batch["batch_id"], version=ver, avoid_formats=avoid, arm=v.get("trial_arm"))
                if v.get("replaces"):
                    nv["replaces"] = v["replaces"]
                batch["videos"].append(nv)
                by_num[num] = nv
                replacements.append(nv)
    if replacements:
        if not dry:
            upload_previews(batch, replacements)
        else:
            for v in replacements:
                v["preview_url"] = f"file://{v['mp4']}"
    return replacements


def schedule_youtube(batch: dict, log: RunLog):
    for v in batch["videos"]:
        if v["status"] != "approved":
            continue
        if publisher.paused():
            log.add({"agent": "producer", "note": "PAUSE present: not scheduling"})
            return
        ensure_local(v)
        out = step(log, publisher, {"video": v, "action": "youtube_schedule"}, v["video_id"])
        if out["ok"]:
            v["status"] = "scheduled"
            v["youtube_id"] = out["post_id"]
            if v.get("replaces"):
                save_batch(batch)      # never upload the new clip twice if the swap fails
                swap_out(batch, v["replaces"], log)
        save_batch(batch)


def swap_out(batch: dict, old_id: str, log: RunLog):
    """The approved replacement is scheduled: take the clip it replaces off the schedule (stays private)."""
    for o in batch["videos"]:
        if o["video_id"] == old_id and o["status"] in ("scheduled", "approved", "pending"):
            if o.get("youtube_id") and not publisher.yt_unschedule(o["youtube_id"]):
                raise RuntimeError(f"could not unschedule {old_id} on YouTube; two clips share one slot")
            o["status"] = "replaced"
            log.add({"agent": "producer", "note": f"{old_id}: replaced by its trial clip"})


def job_trial_swap(day: str, preset: str = "medium") -> list[dict]:
    """Bring a batch that was made before the trial into it: make the short clips for its short slots and
    email them for approval. The clips already approved stay scheduled until the new ones are approved."""
    log = RunLog(day, "trial_swap")
    try:
        check_secrets(["GMAIL_ADDRESS", "GMAIL_APP_PASSWORD", "OWNER_EMAIL"])
        tplan = trial.plan(day)
        batch = next((b for b in load_batches("awaiting") if b["date"] == day), None)
        if not tplan or not batch:
            raise RuntimeError(f"no open batch in the trial for {day}")
        if any(v.get("trial_arm") for v in batch["videos"]):
            log.finish("skipped", reason="this batch is already in the trial")
            return []
        new = []
        for i, (old, t) in enumerate(zip(list(batch["videos"]), tplan)):
            if t["arm"] == "control":
                old["trial_arm"] = "control"
                continue
            seed = int(hashlib.sha256(f"{batch['batch_id']}trial{i}".encode()).hexdigest()[:7], 16)
            nv = make_video(log, day, i, old["slot_utc"], old["number"], t["format"], seed,
                            [v["theme"] for v in batch["videos"] + new], batch["batch_id"], version="b",
                            avoid_formats=[x["format"] for x in tplan], preset=preset, arm="short")
            nv["replaces"] = old["video_id"]
            new.append(nv)
        batch["videos"] += new
        upload_previews(batch, new)
        batch["log"].append({"t": utcnow().isoformat(), "event": "trial clips made: " + ", ".join(v["video_id"] for v in new)})
        save_batch(batch)
        approval_email(batch, new, replacement=True)
        log.finish("ok", videos=[v["video_id"] for v in new])
        return new
    except Exception as e:
        log.finish("error", error=str(e)[:800])
        notify_failure("trial_swap", e)
        raise


def sent_at(msg: dict) -> datetime | None:
    try:
        t = parsedate_to_datetime(msg["date"])
        return t if t.tzinfo else t.replace(tzinfo=timezone.utc)
    except (KeyError, TypeError, ValueError):
        return None


def job_poll(dry_replies: dict | None = None) -> list[dict]:
    """dry_replies: {batch_id: [text, ...]} for dry runs (no IMAP)."""
    now = utcnow()
    log = RunLog(now.date().isoformat(), "poll")
    try:
        dry = dry_replies is not None
        if not dry:
            check_secrets(["GMAIL_ADDRESS", "GMAIL_APP_PASSWORD", "OWNER_EMAIL"])
        touched = []
        for b in load_batches("awaiting"):
            send_pending_approval(b)
            deadline = datetime.fromisoformat(b["deadline_utc"].replace("Z", "+00:00"))
            if dry:
                msgs = [{"message_id": f"dry-{i}", "text": t} for i, t in enumerate(dry_replies.get(b["batch_id"], []))]
            else:
                msgs = mailer.fetch_replies(b["batch_id"])
            new = [m for m in msgs if m["message_id"] not in b["processed_messages"]]
            # GitHub can run the poll up to an hour late: a reply counts by when it was sent, not when it is read
            in_time = [m for m in new if (sent_at(m) or now) <= deadline]
            if now <= deadline or in_time:
                for m in in_time:
                    cur = [v for v in b["videos"] if v["status"] != "replaced"]
                    cmds = mailer.parse_commands(m["text"], len(cur))
                    b["processed_messages"].append(m["message_id"])
                    log.add({"agent": "producer", "note": f"{b['batch_id']}: reply {m['message_id'][:40]} -> {cmds}"})
                    reps = apply_commands(b, cmds, log, dry=dry)
                    save_batch(b)
                    if reps:
                        approval_email(b, reps, replacement=True)
                if not dry:
                    schedule_youtube(b, log)
            if now > deadline:
                for m in [x for x in new if x not in in_time]:  # late replies are recorded but not acted on
                    b["processed_messages"].append(m["message_id"])
                skipped = []
                for v in b["videos"]:
                    if v["status"] in ("pending",):
                        v["status"] = "skipped"
                        skipped.append(v)
                if not dry:
                    schedule_youtube(b, log)
                b["status"] = "closed"
                if not dry:
                    delete_stored_copies(b, log)
                if skipped:
                    txt = (f"The approval deadline for batch #{b['batch_id']} ({b['date']}) has passed.\n"
                           f"Not approved, so NOT posted: " + ", ".join(f"#{v['number']} {v['title']}" for v in skipped))
                    mailer.send(f"[Bounce Breakout] Skipped unapproved videos for {b['date']} #{b['batch_id']}",
                                f"<p>{html.escape(txt)}</p>", txt)
            save_batch(b)
            touched.append(b)
        log.finish("ok")
        return touched
    except Exception as e:
        log.finish("error", error=str(e)[:800])
        notify_failure("poll", e)
        raise


def job_publish(slot: str | None = None) -> list[dict]:
    """Post approved Reels whose slot has arrived (cron at each slot; catches up to 3 h late runs)."""
    now = utcnow()
    log = RunLog(now.date().isoformat(), "publish")
    done = []
    try:
        if publisher.paused():
            log.finish("paused", note="PAUSE file present: published nothing")
            print("PAUSE file present: nothing published")
            return []
        check_secrets(["FB_PAGE_ID", "FB_PAGE_TOKEN"])
        for b in load_batches():
            for v in b["videos"]:
                if v["status"] not in ("scheduled", "approved"):
                    continue
                t = datetime.fromisoformat(v["slot_utc"].replace("Z", "+00:00"))
                if slot and v["slot_hhmm"] != slot and not (timedelta(0) <= now - t <= timedelta(hours=3)):
                    continue
                if not (timedelta(minutes=-5) <= now - t <= timedelta(hours=3)):
                    continue
                if publisher.posted(v["video_id"], "facebook"):
                    continue
                ensure_local(v)
                out = step(log, publisher, {"video": v, "action": "facebook_post"}, v["video_id"])
                if out["ok"]:
                    v["facebook_id"] = out["post_id"]
                    v["status"] = "posted" if v.get("youtube_id") else v["status"]
                    if v.get("youtube_id") and v.get("pinned_comment"):
                        try:
                            v["youtube_comment_id"] = publisher.yt_comment(v["youtube_id"], v["pinned_comment"])
                        except Exception as e:  # noqa: BLE001
                            log.add({"agent": "producer", "note": f"comment failed: {type(e).__name__}"})
                    done.append(v)
                save_batch(b)
            delete_stored_copies(b, log)
            save_batch(b)
        log.finish("ok", posted=[v["video_id"] for v in done])
        return done
    except Exception as e:
        log.finish("error", error=str(e)[:800])
        notify_failure("publish", e)
        raise


def job_post_now(batch_id: str) -> list[dict]:
    """Owner asked to post a batch right now (both platforms), skipping the slot wait.
    Only for batches the owner approved in chat; the batch file must carry status 'manual'."""
    now = utcnow()
    log = RunLog(now.date().isoformat(), "post_now")
    b = json.loads(batch_path(batch_id).read_text())
    if b.get("status") == "closed" and os.environ.get("BB_REOPEN"):
        b["status"] = "manual"
    if b.get("status") != "manual":
        raise SystemExit(f"batch {batch_id} is not a manual post-now batch")
    if publisher.paused():
        log.finish("paused"); print("PAUSE file present: nothing published"); return []
    check_secrets(["YT_CLIENT_ID", "YT_CLIENT_SECRET", "YT_REFRESH_TOKEN", "FB_PAGE_ID", "FB_PAGE_TOKEN"])
    done = []
    try:
        now_iso = now.isoformat().replace("+00:00", "Z")
        for v in b["videos"]:   # every clip goes out now: set all slots before any upload
            if v["status"] != "posted" and not v.get("youtube_id"):
                v["slot_utc"] = now_iso
                v["status"] = "approved"
        for v in b["videos"]:
            if v.get("youtube_id"):  # already on YouTube: make sure it is public now, not scheduled
                st = publisher.yt_status(v["youtube_id"]).get("status", {})
                if st.get("privacyStatus") != "public":
                    publisher.yt_make_public(v["youtube_id"])
                    log.add({"agent": "producer", "note": f"{v['video_id']}: YouTube set public now"})
        for v in b["videos"]:
            if v["status"] == "posted":
                continue
            if not v.get("youtube_id"):
                schedule_youtube(b, log)
            ensure_local(v)
            out = step(log, publisher, {"video": v, "action": "facebook_post"}, v["video_id"])
            if out["ok"]:
                v["facebook_id"] = out["post_id"]
                if v.get("youtube_id"):
                    v["status"] = "posted"
                    done.append(v)
            save_batch(b)
        delete_stored_copies(b, log)
        if all(v["status"] == "posted" for v in b["videos"]):
            b["status"] = "closed"
        save_batch(b)
        log.finish("ok", posted=[v["video_id"] for v in done])
        print(json.dumps([{"video": v["video_id"], "youtube": v.get("youtube_id"), "facebook": v.get("facebook_id")}
                          for v in b["videos"]]))
        return done
    except Exception as e:
        save_batch(b)
        log.finish("error", error=str(e)[:800])
        notify_failure("post_now", e)
        raise


def job_guard() -> int:
    """If PAUSE exists, pull every future YouTube schedule back to plain private."""
    if not publisher.paused():
        print("no PAUSE file: nothing to do")
        return 0
    now = utcnow()
    log = RunLog(now.date().isoformat(), "guard")
    n = 0
    for b in load_batches():
        for v in b["videos"]:
            if v.get("youtube_id") and v["status"] == "scheduled":
                t = datetime.fromisoformat(v["slot_utc"].replace("Z", "+00:00"))
                if t > now and publisher.yt_unschedule(v["youtube_id"]):
                    v["status"] = "paused"
                    n += 1
        save_batch(b)
    log.finish("ok", unscheduled=n)
    return n


def job_analyst() -> dict:
    now = utcnow()
    log = RunLog(now.date().isoformat(), "analyst")
    try:
        out = step(log, analyst, {"now": now.isoformat()})
        cleanup_releases()
        log.finish("ok")
        return out
    except Exception as e:
        log.finish("error", error=str(e)[:800])
        notify_failure("analyst", e)
        raise


def check_secrets(names: list[str] | None = None):
    names = names or ALL_SECRETS
    missing = [n for n in names if not os.environ.get(n)]
    if missing:
        err = mailer.MissingSecret("missing GitHub Actions secret(s): " + ", ".join(missing))
        notify_failure("check-secrets", err)
        raise err
    print("all required secrets are present")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="producer")
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate"); g.add_argument("--date"); g.add_argument("--preset", default="medium")
    ts = sub.add_parser("trial-swap"); ts.add_argument("--date", required=True)
    sub.add_parser("poll")
    pb = sub.add_parser("publish"); pb.add_argument("--slot")
    pn = sub.add_parser("post-now"); pn.add_argument("--batch", required=True)
    sub.add_parser("guard")
    sub.add_parser("analyst")
    cs = sub.add_parser("check-secrets"); cs.add_argument("--only", nargs="*")
    a = ap.parse_args(argv)
    if a.cmd == "generate":
        b = job_generate(a.date, preset=a.preset)
        print(f"batch {b['batch_id']} for {b['date']}: " + "; ".join(v["title"] for v in b["videos"]))
    elif a.cmd == "trial-swap":
        print(json.dumps([v["video_id"] for v in job_trial_swap(a.date)]))
    elif a.cmd == "poll":
        job_poll()
    elif a.cmd == "publish":
        print(json.dumps([v["video_id"] for v in job_publish(a.slot)]))
    elif a.cmd == "post-now":
        job_post_now(a.batch)
    elif a.cmd == "guard":
        print(f"unscheduled {job_guard()} video(s)")
    elif a.cmd == "analyst":
        out = job_analyst()
        print(json.dumps({k: out[k] for k in ("updated_posts", "slots_utc", "summary_sent")}))
    elif a.cmd == "check-secrets":
        check_secrets(a.only or None)


if __name__ == "__main__":
    main()
