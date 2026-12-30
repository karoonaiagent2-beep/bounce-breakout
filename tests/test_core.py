import copy
import json
import math
import random

import numpy as np
import pytest

from agents import copywriter, format_planner, level_designer, mailer, publisher
from agents.contracts import ContractError, validate
from engine import music
from engine.fingerprint import cosine, features, fingerprint
from engine.physics import SUBSTEPS, Sim


def simple_level(n=6, gw=0.5):
    rings = [{"radius": 110 + i * 50, "thickness": 10, "gaps": [[0.0, gw]],
              "law": {"type": "constant", "speed": 0.8 + 0.1 * i, "dir": 1 if i % 2 else -1}} for i in range(n)]
    return {"format": "classic", "mechanics": ["constant_spin"], "rings": rings,
            "balls": {"count": 1, "radius": 12, "restitution": 1.0}, "gravity": [0, 1400],
            "arena": {"shape": "circle", "size": 450}, "win": "escape_all", "break_on_cross": True}


def test_substeps_at_least_10():
    assert SUBSTEPS >= 10


def test_physics_is_deterministic():
    a, b = Sim(simple_level(), 42), Sim(simple_level(), 42)
    a.run(15); b.run(15)
    assert a.events == b.events and a.n_bounces == b.n_bounces
    assert [(x.x, x.y) for x in a.balls] == [(x.x, x.y) for x in b.balls]


def test_ball_actually_escapes_through_gaps():
    sim = Sim(simple_level(gw=1.4), 3)
    sim.run(60)
    assert sim.events, "no escape at all with wide gaps"
    assert all(e["how"] in ("gap", "hp") for e in sim.events)


def test_fingerprint_rounding():
    l1 = simple_level()
    l2 = copy.deepcopy(l1)
    l2["rings"][0]["radius"] += 2          # below 10 px rounding
    l2["rings"][1]["law"]["speed"] += 0.02  # below 0.1 rad/s
    assert fingerprint(l1) == fingerprint(l2)
    l2["rings"][2]["gaps"][0][1] += 0.1     # above 0.02 rad
    assert fingerprint(l1) != fingerprint(l2)


def test_registry_rejects_duplicates(sandbox):
    lv = simple_level()
    fp, ft = fingerprint(lv), features(lv)
    ok, _ = level_designer.check_unique(lv, fp, ft, "2027-01-10")
    assert ok
    level_designer.register(lv, fp, ft, "2027-01-09", "v1", 1)
    ok, why = level_designer.check_unique(lv, fp, ft, "2027-01-10")
    assert not ok and "collision" in why
    lv2 = copy.deepcopy(lv)
    lv2["rings"][0]["radius"] += 30
    ok, why = level_designer.check_unique(lv2, fingerprint(lv2), features(lv2), "2027-01-10")
    assert not ok and ("near-duplicate" in why or "mechanics" in why)


def test_cosine_distinguishes_formats():
    a = simple_level()
    b = copy.deepcopy(a); b["format"] = "race"; b["mechanics"] = ["blink", "swing"]; b["balls"]["count"] = 3
    assert cosine(features(a), features(b)) < 0.92


def test_parse_commands():
    p = mailer.parse_commands
    assert p("APPROVE", 3) == [{"cmd": "APPROVE", "numbers": [1, 2, 3]}]
    assert p("approve 1 3", 3) == [{"cmd": "APPROVE", "numbers": [1, 3]}]
    assert p("REJECT 2 too dark\nAPPROVE 1 3", 3) == [{"cmd": "REJECT", "numbers": [2], "reason": "too dark"},
                                                      {"cmd": "APPROVE", "numbers": [1, 3]}]
    assert p("REGEN 2", 3) == [{"cmd": "REGEN", "numbers": [2], "reason": ""}]
    assert p("Thanks!\n> APPROVE", 3) == []


def test_strip_quoted():
    t = "APPROVE 1\n\nOn Mon, Jan 4, 2027 at 16:30 Studio wrote:\n> REJECT 2\n> APPROVE"
    assert mailer.strip_quoted(t).strip() == "APPROVE 1"


def test_blocklist_catches_known_tune():
    bl = json.load(open("libraries/melody_blocklist.json"))["tunes"]
    twinkle = [60, 60, 67, 67, 69, 69, 67, 65, 65, 64, 64, 62, 62, 60]
    assert music.blocklist_hit(twinkle, bl) == "twinkle"
    assert music.blocklist_hit([p + 5 for p in twinkle], bl) == "twinkle"   # any key


def test_melodies_are_distinct():
    mels = [music.compose(s)["melody"] for s in range(30)]
    fps = {music.melody_fingerprint(m) for m in mels}
    assert len(fps) == 30


def test_mastering_hits_loudness_targets():
    song = music.compose(5)
    bounces = [(0.3 * i, 0, 0) for i in range(150)]
    x = music.render_track(song, 20.0, bounces, [{"t": 5.0, "ring": 0}], 15.0, 5)
    y, lufs, tp = music.master(x)
    assert abs(lufs + 14) < 0.5 and tp <= -1.0


def test_planner_distinct_and_explores():
    out = format_planner.run({"date": "2027-01-04", "count": 3, "seed": 1})
    assert len(set(out["formats"])) == 3
    assert min(out["probabilities"].values()) >= 0.2 / len(out["probabilities"]) - 1e-9


def test_copywriter_titles_unique_and_short():
    lv = simple_level()
    phys = {"bounces": 321, "final_t": 48.7, "winner": None}
    seen = set()
    for i in range(20):
        out = copywriter.run({"level": lv, "physics": phys, "art": {"ball_names": []}, "seed": i, "number": i})
        assert len(out["title"]) <= 60
        assert out["title"].lower() not in seen
        assert "#shorts" in out["hashtags_youtube"] and 3 <= len(out["hashtags_youtube"]) <= 5
        assert len(out["description"].splitlines()) == 2
        assert "like if" not in out["title"].lower()
        seen.add(out["title"].lower())
        copywriter.register(out["title"], f"v{i}", "2027-01-04")


def test_contract_validation():
    validate({"a": 1, "b": "x"}, {"a": "int", "b": "str", "c": "?list"})
    with pytest.raises(ContractError):
        validate({"a": "1"}, {"a": "int"})
    with pytest.raises(ContractError):
        validate({}, {"a": "int"})


def test_pause_blocks_publisher(tmp_path, monkeypatch):
    from agents import contracts
    monkeypatch.setattr(publisher, "ROOT", tmp_path)
    (tmp_path / "PAUSE").write_text("")
    r = publisher.run({"video": {"video_id": "x"}, "action": "facebook_post"})
    assert not r["ok"] and "PAUSE" in r["detail"]


def test_missing_secret_fails_loudly():
    with pytest.raises(mailer.MissingSecret) as e:
        mailer.require("FB_PAGE_TOKEN", "OWNER_EMAIL")
    assert "FB_PAGE_TOKEN" in str(e.value)
    from agents import producer
    with pytest.raises(mailer.MissingSecret):
        producer.check_secrets(["YT_REFRESH_TOKEN"])


def test_safe_zone_check_flags_text_outside():
    from engine.render import Renderer
    lv = simple_level()
    art = {"bg": ["#000000", "#000000"], "bg_style": "gradient", "glow": 0, "stroke": "round", "font": "DejaVu Sans",
           "text": "#ffffff", "accent": "#ff0000", "palette": ["#ff0000"], "ball_colors": ["#ffffff"],
           "ball_names": [], "hook": ["x"], "outro": {"title": "ESCAPED!", "lines": [], "cta": "Follow for more"}}
    r = Renderer(lv, [], [], art, {"final_t": 1.0, "total_s": 2.0, "bounces": 0}, 1)
    r.text("inside", 300, 500, 40)
    assert r.violations == []
    r.text("bottom zone", 300, 1700, 40)
    r.text("right zone", 1000, 500, 40)
    assert len(r.violations) == 2


def test_race_titles_never_claim_one_ball():
    lv = simple_level()
    lv["format"] = "race"; lv["balls"]["count"] = 3
    for i in range(30):
        out = copywriter.run({"level": lv, "physics": {"bounces": 10, "final_t": 49.0, "winner": 1},
                              "art": {"ball_names": ["RED", "BLUE", "YELLOW"]}, "seed": i, "number": i})
        assert "1 ball" not in out["title"].lower() and "one ball" not in out["title"].lower()


def test_thai_commands():
    from agents.mailer import parse_commands
    assert parse_commands("อนุมัติ", 3) == [{"cmd": "APPROVE", "numbers": [1, 2, 3]}]
    assert parse_commands("approve 1 3", 3)[0]["numbers"] == [1, 3]
    c = parse_commands("ปฏิเสธ 2 too fast", 3)
    assert c[0]["cmd"] == "REJECT" and c[0]["numbers"] == [2]


def test_storage_freed_only_after_both_posts(tmp_path, monkeypatch):
    monkeypatch.delenv("GITHUB_REPOSITORY", raising=False)
    from agents import producer
    files = []
    for i in range(3):
        f = tmp_path / f"v{i}.mp4"; f.write_bytes(b"x"); files.append(f)
    b = {"batch_id": "T1", "videos": [
        {"mp4": str(files[0]), "status": "posted", "youtube_id": "y", "facebook_id": "f"},
        {"mp4": str(files[1]), "status": "scheduled", "youtube_id": "y"},          # FB not posted yet
        {"mp4": str(files[2]), "status": "approved", "facebook_id": "f"}]}         # YT missing
    producer.delete_stored_copies(b)
    assert not files[0].exists() and files[1].exists() and files[2].exists()
    assert b["videos"][0]["storage_freed"] and "storage_freed" not in b["videos"][1]


def test_ensure_sheet_rebuilds_from_mp4(tmp_path):
    import subprocess
    from agents import producer
    mp4 = tmp_path / "c.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=red:s=1080x1920:r=30:d=4",
                    "-pix_fmt", "yuv420p", str(mp4)], check=True)
    v = {"video_id": "x", "mp4": str(mp4), "duration": 4.0, "contact_sheet": str(tmp_path / "s" / "x.jpg")}
    producer.ensure_sheet(v)
    assert (tmp_path / "s" / "x.jpg").stat().st_size > 0


# ------------------------------------------------------------------ crowd formats (overflow, saw_split)
def crowd_level(saws=False, n=4):
    rings = [{"radius": 150 + i * 60, "thickness": 12, "gaps": [], "hp": None,
              "law": {"type": "constant", "speed": 0.6, "dir": 1}} for i in range(n)]
    lv = {"format": "saw_split" if saws else "overflow", "crowd": True, "sim_seed": 5, "mechanics": [],
          "rings": rings, "balls": {"count": 1, "radius": 6.0}, "gravity": [0, 700],
          "arena": {"shape": "circle", "size": 450}, "vmin": 150, "vmax": 1300, "friction": 0.08}
    if saws:
        lv["saws"] = [{"orbit": 0.45, "phase": 0.0, "speed": 0.9, "radius": 36, "spin": 6}]
    return lv


def test_crowd_hp_solve_replays_exactly():
    from engine.crowd import CrowdSim, solve_hp
    from engine.physics import PACING, new_sim
    lv = crowd_level()
    assert solve_hp(lv)
    assert all(r["hp"] > 0 for r in lv["rings"])
    sim = new_sim(lv, 123)
    assert isinstance(sim, CrowdSim)
    ok, why = sim.run(PACING["final_max"] + 0.1, pacing=PACING)
    assert ok, why
    assert len(sim.events) == 4 and abs(sim.final_t - 49.4) < 0.1
    assert len(sim.balls) > 300          # it really multiplied


def test_crowd_saw_destroys_balls():
    from engine.crowd import CrowdSim
    sim = CrowdSim(crowd_level(saws=True), 0)
    sim.run(20)
    assert sim.killed > 0


def test_split_changes_colour():
    lv = simple_level()
    lv["split_on_escape"] = True
    sim = Sim(lv, 3)
    sim.run(40)
    if len(sim.balls) > 1:
        assert len({b.color for b in sim.balls}) >= 1 and any(b.color != 0 for b in sim.balls)


def test_polygon_rings_hold_balls_and_gears_fling():
    from engine.crowd import CrowdSim, solve_hp
    lv = crowd_level()
    for r in lv["rings"]:
        r["sides"] = 6
    lv["saws"] = [{"kind": "gear", "orbit": 0.0, "phase": 0.0, "speed": 0.0, "radius": 45, "spin": 3.0}]
    sim = CrowdSim(lv, 0)
    sim.run(6)
    R = lv["rings"][0]["radius"]
    d = np.hypot(sim.x, sim.y)
    assert (d <= R + 1).all()             # nobody leaks through a hexagon corner
    assert (d >= 45).all()                # nobody inside the gear
    assert solve_hp(lv)


# ------------------------------------------------------------------ short clip trial
TRIAL = {"id": "t", "start": "2026-12-29", "days": 7, "formats": ["shrinking_arena", "countdown", "gravity_flip", "classic"]}


def test_trial_plan_rotates_control_and_ends():
    from agents import trial
    days = [f"2026-12-{d}" for d in (29, 30, 31)] + [f"2027-01-0{d}" for d in range(1, 5)]
    plans = [trial.plan(d, TRIAL) for d in days]
    for p in plans:
        assert [x["arm"] for x in p].count("short") == 2 and len({x["format"] for x in p}) == 3
    assert {[x["arm"] for x in p].index("control") for p in plans} == {0, 1, 2}
    assert plans[0][2] == {"arm": "control", "format": "shrinking_arena"}
    assert trial.plan("2026-12-28", TRIAL) is None and trial.plan("2027-01-05", TRIAL) is None


def test_short_pacing_rejects_late_first_break():
    from agents.qa_inspector import _pacing_ok
    from engine.physics import PACING, PACING_SHORT, pacing_for
    assert pacing_for({"pace": "short"}) is PACING_SHORT and pacing_for({}) is PACING
    ev = lambda ts: {"events": [{"t": t} for t in ts]}
    assert _pacing_ok(ev([3, 9, 15, 21, 28]), PACING_SHORT)
    assert not _pacing_ok(ev([5, 11, 16, 22, 28]), PACING_SHORT)
    assert not _pacing_ok(ev([3, 9, 15, 21, 28]), PACING)


def _swap_batch(new_status):
    return {"batch_id": "T2", "videos": [
        {"video_id": "a", "number": 1, "status": "scheduled", "youtube_id": "old"},
        {"video_id": "b", "number": 1, "status": new_status, "replaces": "a"}]}


def test_trial_clip_replaces_old_only_once_approved(monkeypatch):
    from agents import producer
    pulled = []
    monkeypatch.setattr(producer, "ensure_local", lambda v: v)
    monkeypatch.setattr(producer, "step", lambda *a, **k: {"ok": True, "post_id": "new"})
    monkeypatch.setattr(producer.publisher, "paused", lambda: False)
    monkeypatch.setattr(producer.publisher, "yt_unschedule", lambda i: pulled.append(i) or True)
    log = producer.RunLog("2026-12-29", "t")
    b = _swap_batch("pending")
    producer.schedule_youtube(b, log)
    assert b["videos"][0]["status"] == "scheduled" and pulled == []
    b["log"] = []
    producer.apply_commands(b, [{"cmd": "APPROVE", "numbers": [1]}], log)
    producer.schedule_youtube(b, log)
    assert pulled == ["old"] and [v["status"] for v in b["videos"]] == ["replaced", "scheduled"]


def test_trial_compare_uses_similar_length_score():
    from agents import trial
    rows = [{"platform": "youtube", "video_id": v, "metrics": {"views": 100, "avg_view_s": s, "avg_view_pct": p}}
            for v, s, p in (("x", 20.0, 0.7), ("y", 25.0, 0.45))]
    ret = {"x": {"curve": [[0.0, 1.0, 0.6], [0.5, 0.7, 0.8]]}, "y": {"curve": [[0.0, 1.0, 0.4]]}}
    out = trial.compare(rows, ret, {"x": "short", "y": "control"})
    assert out["short"]["relative"] == 0.7 and out["control"]["relative"] == 0.4 and out["short"]["clips"] == 1


def test_solid_rings_have_no_gap_walls():
    for s in range(400):   # about 1 design in 80 used to crash here
        Sim(level_designer.build("gravity_flip", random.Random(s), set(), "short"), 1)


def _fake_generate(monkeypatch, make):
    from agents import producer
    monkeypatch.setattr(producer, "make_video", make)
    monkeypatch.setattr(producer, "notify_failure", lambda *a: None)
    monkeypatch.setattr(producer, "send_pending_approval", lambda b: False)
    return producer


def test_short_clip_failure_falls_back_to_normal_clip(monkeypatch, sandbox):
    def make(log, day, i, slot, number, fmt, seed, themes, batch_id, arm=None, **kw):
        if arm == "short":
            raise RuntimeError("no seed")
        return {"video_id": str(number), "format": fmt, "theme": str(i), "mp4": "x.mp4", "arm": arm}
    producer = _fake_generate(monkeypatch, make)
    b = producer.job_generate("2026-12-30", dry=True)
    assert b["status"] == "awaiting" and [v["arm"] for v in b["videos"]] == ["control", None, None]


def test_half_made_batch_is_hidden_from_poll_and_made_again(monkeypatch, sandbox):
    broken = [True]

    def make(log, day, i, slot, number, fmt, seed, themes, batch_id, arm=None, **kw):
        if i == 1 and broken[0]:
            raise RuntimeError("no seed")
        return {"video_id": str(number), "format": fmt, "theme": str(i), "mp4": "x.mp4", "preview_url": None}
    producer = _fake_generate(monkeypatch, make)
    with pytest.raises(RuntimeError):
        producer.job_generate("2026-12-30", dry=True)
    assert producer.load_batches("awaiting") == [] and len(producer.load_batches("making")) == 1
    broken[0] = False
    b = producer.job_generate("2026-12-30", dry=True)
    assert len(b["videos"]) == 3 and not producer.half_made(b)
    assert producer.half_made({"status": "awaiting", "email_sent": False, "videos": [{"preview_url": None}]})


@pytest.mark.parametrize("sent, status", [("10:40", "approved"), ("11:05", "skipped")])
def test_reply_counts_by_when_it_was_sent(monkeypatch, sandbox, sent, status):
    from datetime import datetime, timezone
    from agents import producer
    producer.save_batch({"batch_id": "B1", "date": "2026-12-30", "status": "awaiting", "email_sent": True,
                         "deadline_utc": "2026-12-30T11:00:00Z", "processed_messages": [], "log": [],
                         "videos": [{"video_id": "x-1", "number": 1, "title": "t", "status": "pending"}]})
    monkeypatch.setattr(producer, "utcnow", lambda: datetime(2026, 12, 30, 11, 15, tzinfo=timezone.utc))
    for name in ("check_secrets", "schedule_youtube", "delete_stored_copies"):
        monkeypatch.setattr(producer, name, lambda *a: None)
    monkeypatch.setattr(producer.mailer, "send", lambda *a, **k: None)
    monkeypatch.setattr(producer.mailer, "fetch_replies", lambda b: [
        {"message_id": "m", "text": "Approve", "date": f"Wed, 30 Dec 2026 {sent}:00 +0000"}])
    producer.job_poll()
    b = producer.load_batches()[0]
    assert b["videos"][0]["status"] == status and b["status"] == "closed" and b["processed_messages"] == ["m"]
