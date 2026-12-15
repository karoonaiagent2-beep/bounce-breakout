"""Composer: an original seeded melody per video, checked against our history and a
blocklist of well-known tunes (interval 6-grams), then rendered and mastered."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.io import wavfile

from agents.contracts import append_jsonl, data_dir, load_lib, read_jsonl
from engine import music

NAME = "composer"
INPUT = {"seed": "int", "out_wav": "str", "total_s": "float", "final_t": "float", "bounces": "list", "escapes": "list"}
OUTPUT = {"song": "dict", "melody_fp": "str", "lufs": "float", "true_peak": "float", "wav": "str", "tries": "int"}


def pick_song(seed: int):
    blocklist = load_lib("melody_blocklist.json")["tunes"]
    prev_rows = read_jsonl(data_dir() / "melodies.jsonl")
    prev_fps = {r["fp"] for r in prev_rows}
    prev_grams = [r["grams"] for r in prev_rows]
    for i in range(500):
        song = music.compose(seed * 1009 + i)
        mel = song["melody"]
        fp = music.melody_fingerprint(mel)
        if fp in prev_fps:
            continue
        if music.blocklist_hit(mel, blocklist):
            continue
        if music.too_similar(mel, prev_grams):
            continue
        return song, fp, i + 1
    raise RuntimeError("no original melody found in 500 tries")


def register(song: dict, fp: str, video_id: str, on_date: str):
    grams = sorted(music.ngrams(music.intervals(song["melody"])))
    append_jsonl(data_dir() / "melodies.jsonl", {"date": on_date, "video_id": video_id, "fp": fp,
                                                 "grams": [list(g) for g in grams], "mode": song["mode"],
                                                 "timbre": song["timbre"], "tempo": song["tempo"]})


def run(inp: dict) -> dict:
    song, fp, tries = pick_song(inp["seed"])
    track = music.render_track(song, inp["total_s"], inp["bounces"], inp["escapes"], inp["final_t"], inp["seed"])
    track, lufs, tp = music.master(track)
    out = Path(inp["out_wav"])
    out.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(out, music.SR, np.clip(track, -1, 1).astype(np.float32))
    return {"song": song, "melody_fp": fp, "lufs": round(lufs, 2), "true_peak": round(tp, 2), "wav": str(out),
            "tries": tries}
