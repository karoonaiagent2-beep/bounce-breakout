"""Publisher: YouTube Data API v3 (videos.insert private + status.publishAt) and the
Facebook Page Reels Publishing API (start, upload, finish). Records post IDs in data/posts.jsonl."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

from datetime import datetime, timedelta, timezone

import requests

from agents.contracts import ROOT, append_jsonl, config, data_dir, read_jsonl
from agents.mailer import require

NAME = "publisher"
INPUT = {"video": "dict", "action": "str"}
OUTPUT = {"ok": "bool", "platform": "str", "post_id": "?str", "detail": "?str"}

TOKEN_URL = "https://oauth2.googleapis.com/token"
YT_UPLOAD = "https://www.googleapis.com/upload/youtube/v3/videos"
YT_API = "https://www.googleapis.com/youtube/v3"


def paused() -> bool:
    return (ROOT / "PAUSE").exists()


# ------------------------------------------------------------------ YouTube
def yt_token() -> str:
    s = require("YT_CLIENT_ID", "YT_CLIENT_SECRET", "YT_REFRESH_TOKEN")
    r = requests.post(TOKEN_URL, data={"client_id": s["YT_CLIENT_ID"], "client_secret": s["YT_CLIENT_SECRET"],
                                       "refresh_token": s["YT_REFRESH_TOKEN"], "grant_type": "refresh_token"},
                      timeout=60)
    if r.status_code != 200:
        raise RuntimeError(f"YouTube token refresh failed (HTTP {r.status_code})")
    return r.json()["access_token"]


def yt_upload(mp4: str, title: str, description: str, tags: list[str], publish_at: str | None,
              privacy: str = "private") -> str:
    cfg = config()
    tok = yt_token()
    status = {"privacyStatus": privacy, "selfDeclaredMadeForKids": bool(cfg["made_for_kids"]),
              "embeddable": True, "license": "youtube"}
    if publish_at:
        status["publishAt"] = publish_at
        status["privacyStatus"] = "private"   # required for scheduled publishing
    body = {"snippet": {"title": title, "description": description, "tags": [t.lstrip("#") for t in tags],
                        "categoryId": cfg["youtube_category_id"], "defaultLanguage": cfg["youtube_default_language"],
                        "defaultAudioLanguage": cfg["youtube_default_language"]},
            "status": status}
    size = Path(mp4).stat().st_size
    r = requests.post(f"{YT_UPLOAD}?uploadType=resumable&part=snippet,status",
                      headers={"Authorization": f"Bearer {tok}", "Content-Type": "application/json; charset=UTF-8",
                               "X-Upload-Content-Type": "video/mp4", "X-Upload-Content-Length": str(size)},
                      data=json.dumps(body), timeout=60)
    if r.status_code not in (200, 201):
        raise RuntimeError(f"YouTube upload init failed (HTTP {r.status_code}): {r.text[:300]}")
    url = r.headers["Location"]
    with open(mp4, "rb") as f:
        r = requests.put(url, headers={"Authorization": f"Bearer {tok}", "Content-Type": "video/mp4"},
                         data=f, timeout=900)
    if r.status_code not in (200, 201):
        raise RuntimeError(f"YouTube upload failed (HTTP {r.status_code}): {r.text[:300]}")
    return r.json()["id"]


def yt_comment(video_id: str, text: str) -> str | None:
    """Post the question as a top-level comment. (The API cannot pin comments: pin it in Studio if wanted.)"""
    tok = yt_token()
    r = requests.post(f"{YT_API}/commentThreads?part=snippet", headers={"Authorization": f"Bearer {tok}"},
                      json={"snippet": {"videoId": video_id, "topLevelComment": {"snippet": {"textOriginal": text}}}},
                      timeout=60)
    return r.json().get("id") if r.status_code == 200 else None


def yt_unschedule(video_id: str) -> bool:
    """Kill switch: keep a scheduled video private and drop its publishAt."""
    tok = yt_token()
    r = requests.put(f"{YT_API}/videos?part=status", headers={"Authorization": f"Bearer {tok}"},
                     json={"id": video_id, "status": {"privacyStatus": "private",
                                                      "selfDeclaredMadeForKids": bool(config()["made_for_kids"])}},
                     timeout=60)
    return r.status_code == 200


def yt_make_public(video_id: str) -> bool:
    """Publish now: public, no publishAt."""
    tok = yt_token()
    r = requests.put(f"{YT_API}/videos?part=status", headers={"Authorization": f"Bearer {tok}"},
                     json={"id": video_id, "status": {"privacyStatus": "public", "embeddable": True,
                                                      "license": "youtube",
                                                      "selfDeclaredMadeForKids": bool(config()["made_for_kids"])}},
                     timeout=60)
    if r.status_code != 200:
        raise RuntimeError(f"YouTube make-public failed (HTTP {r.status_code}): {r.text[:300]}")
    return True


def yt_status(video_id: str) -> dict:
    tok = yt_token()
    r = requests.get(f"{YT_API}/videos", params={"part": "status,statistics", "id": video_id},
                     headers={"Authorization": f"Bearer {tok}"}, timeout=60)
    items = r.json().get("items", []) if r.status_code == 200 else []
    return items[0] if items else {}


def yt_delete(video_id: str) -> bool:
    tok = yt_token()
    r = requests.delete(f"{YT_API}/videos", params={"id": video_id}, headers={"Authorization": f"Bearer {tok}"},
                        timeout=60)
    return r.status_code == 204


# ------------------------------------------------------------------ Facebook Reels
def fb_base() -> str:
    return f"https://graph.facebook.com/{config()['graph_api_version']}"


def fb_reel(mp4: str, description: str, publish: bool = True) -> str:
    s = require("FB_PAGE_ID", "FB_PAGE_TOKEN")
    page, tok = s["FB_PAGE_ID"], s["FB_PAGE_TOKEN"]
    r = requests.post(f"{fb_base()}/{page}/video_reels", data={"upload_phase": "start", "access_token": tok}, timeout=60)
    if r.status_code != 200:
        raise RuntimeError(f"Reels start failed (HTTP {r.status_code}): {r.text[:300]}")
    vid = r.json()["video_id"]
    up_url = r.json().get("upload_url") or f"https://rupload.facebook.com/video-upload/{config()['graph_api_version']}/{vid}"
    size = Path(mp4).stat().st_size
    with open(mp4, "rb") as f:
        r = requests.post(up_url, headers={"Authorization": f"OAuth {tok}", "offset": "0", "file_size": str(size),
                                         "Content-Type": "application/octet-stream"},
                          data=f, timeout=900)
    if r.status_code != 200 or not r.json().get("success", False):
        raise RuntimeError(f"Reels upload failed (HTTP {r.status_code}): {r.text[:300]}")
    data = {"upload_phase": "finish", "video_id": vid, "access_token": tok, "description": description,
            "video_state": "PUBLISHED" if publish else "DRAFT"}
    r = requests.post(f"{fb_base()}/{page}/video_reels", data=data, timeout=120)
    if r.status_code != 200 or not r.json().get("success", False):
        raise RuntimeError(f"Reels finish failed (HTTP {r.status_code}): {r.text[:300]}")
    # wait for processing (best effort, ~3 min)
    for _ in range(18):
        st = requests.get(f"{fb_base()}/{vid}", params={"fields": "status", "access_token": tok}, timeout=60).json()
        phase = st.get("status", {}).get("video_status")
        if phase in ("ready", "published") or st.get("status", {}).get("publishing_phase", {}).get("status") == "complete":
            break
        if phase == "error":
            raise RuntimeError(f"Reels processing error: {json.dumps(st.get('status'))[:300]}")
        time.sleep(10)
    return vid


def fb_delete(video_id: str) -> bool:
    s = require("FB_PAGE_TOKEN")
    r = requests.delete(f"{fb_base()}/{video_id}", params={"access_token": s["FB_PAGE_TOKEN"]}, timeout=60)
    return r.status_code == 200


# ------------------------------------------------------------------ records
def record(video: dict, platform: str, post_id: str, extra: dict | None = None):
    row = {"video_id": video["video_id"], "batch_id": video.get("batch_id"), "platform": platform,
           "post_id": post_id, "slot_utc": video.get("slot_utc"), "title": video.get("title"),
           "format": video.get("format"), "theme": video.get("theme"), "mechanics": video.get("mechanics"),
           "slot": video.get("slot_hhmm"), "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    row.update(extra or {})
    append_jsonl(data_dir() / "posts.jsonl", row)


def posted(video_id: str, platform: str) -> dict | None:
    for r in read_jsonl(data_dir() / "posts.jsonl"):
        if r["video_id"] == video_id and r["platform"] == platform:
            return r
    return None


def caption(video: dict, platform: str) -> str:
    tags = video["hashtags_youtube"] if platform == "youtube" else video["hashtags_facebook"]
    return f"{video['description']}\n\n{' '.join(tags)}"


def run(inp: dict) -> dict:
    v, action = inp["video"], inp["action"]
    if paused():
        return {"ok": False, "platform": action, "post_id": None, "detail": "PAUSE file present: nothing published"}
    if action == "youtube_schedule":
        if posted(v["video_id"], "youtube"):
            return {"ok": True, "platform": "youtube", "post_id": posted(v["video_id"], "youtube")["post_id"],
                    "detail": "already scheduled"}
        slot = datetime.fromisoformat(v["slot_utc"].replace("Z", "+00:00"))
        if slot <= datetime.now(timezone.utc) + timedelta(minutes=10):   # "post now": go public at once
            vid = yt_upload(v["mp4"], v["title"], caption(v, "youtube"), v["hashtags_youtube"], None, privacy="public")
            record(v, "youtube", vid, {"publish_at": None, "made_for_kids": bool(config()["made_for_kids"])})
            return {"ok": True, "platform": "youtube", "post_id": vid, "detail": "published now"}
        vid = yt_upload(v["mp4"], v["title"], caption(v, "youtube"), v["hashtags_youtube"], v["slot_utc"])
        record(v, "youtube", vid, {"publish_at": v["slot_utc"], "made_for_kids": bool(config()["made_for_kids"])})
        return {"ok": True, "platform": "youtube", "post_id": vid, "detail": f"scheduled for {v['slot_utc']}"}
    if action == "facebook_post":
        if posted(v["video_id"], "facebook"):
            return {"ok": True, "platform": "facebook", "post_id": posted(v["video_id"], "facebook")["post_id"],
                    "detail": "already posted"}
        vid = fb_reel(v["mp4"], f"{v['title']}\n{caption(v, 'facebook')}")
        record(v, "facebook", vid)
        return {"ok": True, "platform": "facebook", "post_id": vid, "detail": "published"}
    raise ValueError(f"unknown action {action}")
