"""QA Inspector: technical and honesty checks on a finished MP4, plus a 4-still contact sheet."""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

from agents.contracts import config, data_dir, read_jsonl
from engine.physics import pacing_for

NAME = "qa_inspector"
INPUT = {"mp4": "str", "physics": "dict", "level": "dict", "fingerprint": "str", "render": "dict",
         "contact_sheet": "str", "check_registry": "?bool"}
OUTPUT = {"passed": "bool", "checks": "dict", "contact_sheet": "str", "metrics": "dict"}


def ffprobe(path: str) -> dict:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", path],
                         capture_output=True, text=True, check=True).stdout
    return json.loads(out)


def loudness(path: str) -> tuple[float, float]:
    r = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", path, "-map", "0:a", "-af", "ebur128=peak=true",
                        "-f", "null", "-"], capture_output=True, text=True)
    txt = r.stderr[r.stderr.rfind("Summary:"):]
    i = float(re.search(r"I:\s+(-?[\d.]+) LUFS", txt).group(1))
    tp = float(re.search(r"Peak:\s+(-?[\d.]+) dBFS", txt).group(1))
    return i, tp


def black_and_frozen(path: str) -> tuple[list, list]:
    r = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", path, "-map", "0:v",
                        "-vf", "blackdetect=d=0.5:pix_th=0.06,freezedetect=n=-60dB:d=2", "-f", "null", "-"],
                       capture_output=True, text=True)
    blacks = re.findall(r"black_start:([\d.]+)", r.stderr)
    freezes = re.findall(r"freeze_start: ([\d.]+)", r.stderr)
    return blacks, freezes


def contact_sheet(path: str, duration: float, out: str):
    ts = [duration * f for f in (0.08, 0.40, 0.72, 0.96)]
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    inputs = []
    for t in ts:
        inputs += ["-ss", f"{t:.2f}", "-i", path]
    flt = ";".join(f"[{i}:v]scale=270:480,setsar=1[v{i}]" for i in range(4)) + ";" + \
          "".join(f"[v{i}]" for i in range(4)) + "hstack=inputs=4[out]"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *inputs, "-filter_complex", flt, "-map", "[out]",
                    "-frames:v", "1", "-q:v", "3", out], check=True)
    return out


def run(inp: dict) -> dict:
    cfg = config()
    path = inp["mp4"]
    info = ffprobe(path)
    v = next(s for s in info["streams"] if s["codec_type"] == "video")
    a = next((s for s in info["streams"] if s["codec_type"] == "audio"), None)
    dur = float(info["format"]["duration"])
    num, den = map(int, v["r_frame_rate"].split("/"))
    fps = num / den
    size_mb = Path(path).stat().st_size / 1e6
    lufs, tp = loudness(path)
    blacks, freezes = black_and_frozen(path)
    phys, level = inp["physics"], inp["level"]
    n_rings = len(level["rings"])
    short = level.get("pace") == "short"
    checks = {
        ("duration_27_32" if short else "duration_55_59"): (27.0 <= dur <= 32.0) if short else (55.0 <= dur <= 59.0),
        "resolution_1080x1920": (v["width"], v["height"]) == (1080, 1920),
        "fps_30": abs(fps - 30) < 0.01,
        "video_h264": v["codec_name"] == "h264",
        "audio_aac_stereo_48k": bool(a) and a["codec_name"] == "aac" and a.get("channels") == 2 and a.get("sample_rate") == "48000",
        "audio_bitrate_192k": bool(a) and 150_000 <= int(a.get("bit_rate", 0) or 0) <= 230_000,
        "loudness_about_-14": abs(lufs + 14) <= 1.0,
        "true_peak_le_-1": tp <= -1.0,
        "no_black_frames": not blacks,
        "no_frozen_frames": not freezes,
        "text_in_safe_zones": inp["render"].get("violation_count", 1) == 0,
        "file_size_ok": size_mb <= cfg.get("max_file_mb", 120),
        "escape_happened": phys.get("final_t") is not None and len(phys.get("events", [])) == n_rings
                           and inp["render"].get("events_match", False),
        "pacing_rules": _pacing_ok(phys, pacing_for(level)),
    }
    if inp.get("check_registry", True):
        reg = {r["fingerprint"] for r in read_jsonl(data_dir() / "levels.jsonl")}
        checks["fingerprint_new"] = inp["fingerprint"] not in reg
    sheet = contact_sheet(path, dur, inp["contact_sheet"])
    return {"passed": all(checks.values()), "checks": checks, "contact_sheet": sheet,
            "metrics": {"duration": round(dur, 3), "fps": fps, "lufs": lufs, "true_peak": tp,
                        "size_mb": round(size_mb, 2), "blacks": blacks, "freezes": freezes}}


def _pacing_ok(phys: dict, pacing: dict) -> bool:
    ts = [e["t"] for e in phys.get("events", [])]
    if not ts:
        return False
    if not pacing["first_min"] <= ts[0] <= pacing.get("first_max", 1e9):
        return False
    if not pacing["final_min"] <= ts[-1] <= pacing["final_max"]:
        return False
    gaps = [b - a for a, b in zip([0.0] + ts, ts)]
    return all(g <= pacing["gap_max"] for g in gaps) and all(g >= pacing["gap_min"] for g in gaps[1:])
