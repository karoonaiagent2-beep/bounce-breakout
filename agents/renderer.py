"""Renderer agent: re-runs the recorded simulation (must match the Physics Engineer's
events exactly) and renders one MP4 with cairo + OpenCV glow piped to ffmpeg."""
from __future__ import annotations

from pathlib import Path

from engine.physics import new_sim
from engine.render import Renderer, render_video

NAME = "renderer"
INPUT = {"level": "dict", "seed": "int", "physics": "dict", "art": "dict", "wav": "str", "out_mp4": "str",
         "preset": "?str"}
OUTPUT = {"mp4": "str", "frames": "int", "violation_count": "int", "safe_zone_violations": "list",
          "events_match": "bool"}


def run(inp: dict) -> dict:
    phys = inp["physics"]
    sim = new_sim(inp["level"], inp["seed"])
    sim.run(phys["total_s"], record=True)
    ev_a = [(e["ring"], round(e["t"], 4)) for e in sim.events]
    ev_b = [(e["ring"], round(e["t"], 4)) for e in phys["events"]]
    match = ev_a[: len(ev_b)] == ev_b and abs((sim.final_t or -1) - phys["final_t"]) < 1e-3
    if not match:
        raise RuntimeError("recorded simulation does not match the pacing run (determinism broken)")
    r = Renderer(inp["level"], sim.frames, sim.events, inp["art"], phys, inp["seed"])
    out = Path(inp["out_mp4"])
    out.parent.mkdir(parents=True, exist_ok=True)
    # thousands of small balls compress badly: a slightly higher CRF keeps crowd clips well under the size cap
    crf = 21 if inp["level"].get("crowd") else 17
    rep = render_video(r, Path(inp["wav"]), out, crf=crf, preset=inp.get("preset") or "medium")
    return {"mp4": str(out), "frames": rep["frames"], "violation_count": rep["violation_count"],
            "safe_zone_violations": rep["safe_zone_violations"], "events_match": match}
