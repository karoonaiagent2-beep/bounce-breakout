"""Original seeded music: melody generation, interval fingerprints and a small synth.

Everything is computed here from a seed: no samples, no third-party audio."""
from __future__ import annotations

import hashlib
import math
import random

import numpy as np

SR = 48000

MODES = {
    "ionian": [0, 2, 4, 5, 7, 9, 11], "dorian": [0, 2, 3, 5, 7, 9, 10], "mixolydian": [0, 2, 4, 5, 7, 9, 10],
    "aeolian": [0, 2, 3, 5, 7, 8, 10], "lydian": [0, 2, 4, 6, 7, 9, 11], "phrygian": [0, 1, 3, 5, 7, 8, 10],
    "harmonic_minor": [0, 2, 3, 5, 7, 8, 11], "major_pent": [0, 2, 4, 7, 9], "minor_pent": [0, 3, 5, 7, 10],
    "whole_tone": [0, 2, 4, 6, 8, 10], "melodic_minor": [0, 2, 3, 5, 7, 9, 11],
}
PROGRESSIONS = [[0, 4, 5, 3], [0, 5, 3, 4], [0, 3, 4, 4], [5, 3, 0, 4], [0, 2, 5, 4], [0, 5, 1, 4],
                [0, 3, 0, 4], [5, 4, 3, 4], [0, 1, 3, 4], [3, 4, 2, 5], [0, 6, 5, 4], [0, 4, 1, 3]]
TIMBRES = ["glass_bell", "soft_square", "pluck", "marimba", "fm_bell", "warm_saw", "kalimba", "chip_pulse"]


# ------------------------------------------------------------------ composition
def compose(seed: int) -> dict:
    rng = random.Random(seed)
    mode = rng.choice(list(MODES))
    scale = MODES[mode]
    root = rng.randint(55, 66)  # G3..F#4
    tempo = rng.randint(84, 136)
    prog = rng.choice(PROGRESSIONS)
    timbre = rng.choice(TIMBRES)
    pad = rng.choice(["sine_pad", "string_pad", "hollow_pad"])
    deg = len(scale)

    def pitch(d, octave=0):
        return root + 12 * (d // deg + octave) + scale[d % deg]

    # motif: 8 scale-degree steps, mostly stepwise with one leap, no long repeats
    motif = [0]
    for i in range(7):
        step = rng.choice([-2, -1, -1, 1, 1, 2, 2, -3, 3] if i != 3 else [-4, 4, -3, 3])
        motif.append(motif[-1] + step)
    melody_deg = []
    for bar, chord in enumerate(prog * 2):
        var = rng.choice(["same", "inv", "retro", "shift"]) if bar else "same"
        m = list(motif)
        if var == "inv":
            m = [m[0] - (x - m[0]) for x in m]
        elif var == "retro":
            m = m[::-1]
        elif var == "shift":
            m = [x + rng.choice([-1, 1, 2]) for x in m]
        base = chord % deg
        bar_notes = [base + x - m[0] + rng.choice([0, 0, 0, 2]) for x in m[:4]]
        melody_deg += bar_notes
    # keep inside a comfortable range
    mn = min(melody_deg)
    shift = -mn if mn < -3 else 0
    melody = [pitch(d + shift, 1) for d in melody_deg]
    while max(melody) > 96:
        melody = [p - 12 for p in melody]
    while min(melody) < 62:
        melody = [p + 12 for p in melody]
    return {"seed": seed, "mode": mode, "root": root, "tempo": tempo, "progression": prog, "timbre": timbre,
            "pad": pad, "melody": melody, "scale": scale}


def intervals(melody: list[int]) -> list[int]:
    return [b - a for a, b in zip(melody, melody[1:])]


def ngrams(iv: list[int], n: int = 6) -> set:
    return {tuple(iv[i:i + n]) for i in range(len(iv) - n + 1)}


def melody_fingerprint(melody: list[int]) -> str:
    return hashlib.sha256(",".join(map(str, intervals(melody))).encode()).hexdigest()


def blocklist_hit(melody: list[int], blocklist: dict) -> str | None:
    grams = ngrams(intervals(melody))
    for name, iv in blocklist.items():
        if grams & ngrams(iv):
            return name
    # transposition-invariant also by inversion? intervals already are; also check exact reversal
    return None


def too_similar(melody: list[int], previous: list[list[int]], max_share: float = 0.25) -> bool:
    g = ngrams(intervals(melody))
    if not g:
        return True
    for p in previous:
        if len(g & set(map(tuple, p))) / len(g) > max_share:
            return True
    return False


# ------------------------------------------------------------------ synthesis
def midi_hz(m: float) -> float:
    return 440.0 * 2 ** ((m - 69) / 12)


def _env(n, a, d, s, r_len):
    a_n, d_n, r_n = int(a * SR), int(d * SR), int(r_len * SR)
    env = np.full(n, s, dtype=np.float32)
    a_n = max(1, min(a_n, n))
    env[:a_n] = np.linspace(0, 1, a_n)
    if d_n > 0 and a_n < n:
        e = min(n, a_n + d_n)
        env[a_n:e] = np.linspace(1, s, e - a_n)
    if r_n > 0:
        env[-r_n:] *= np.linspace(1, 0, r_n)
    return env


def tone(timbre: str, m: float, dur: float, vel: float = 0.8) -> np.ndarray:
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float32) / SR
    f = midi_hz(m)
    if timbre == "glass_bell":
        y = np.sin(2 * np.pi * f * t) + 0.4 * np.sin(2 * np.pi * f * 2.76 * t) * np.exp(-t * 6) + 0.2 * np.sin(2 * np.pi * f * 5.4 * t) * np.exp(-t * 9)
        y *= np.exp(-t * 3.5)
    elif timbre == "soft_square":
        y = sum(np.sin(2 * np.pi * f * k * t) / k for k in (1, 3, 5, 7)) * 0.8
        y *= _env(n, 0.005, 0.12, 0.4, min(0.15, dur / 2))
    elif timbre == "pluck":
        y = sum(np.sin(2 * np.pi * f * k * t) * np.exp(-t * (4 + 3 * k)) / k for k in range(1, 7))
    elif timbre == "marimba":
        y = np.sin(2 * np.pi * f * t) * np.exp(-t * 7) + 0.25 * np.sin(2 * np.pi * f * 4 * t) * np.exp(-t * 22)
    elif timbre == "fm_bell":
        mod = np.sin(2 * np.pi * f * 1.4 * t) * 2.2 * np.exp(-t * 4)
        y = np.sin(2 * np.pi * f * t + mod) * np.exp(-t * 3)
    elif timbre == "warm_saw":
        y = sum(np.sin(2 * np.pi * f * k * t * (1.003 if k % 2 else 0.997)) / k for k in range(1, 9)) * 0.6
        y *= _env(n, 0.01, 0.2, 0.3, min(0.2, dur / 2))
    elif timbre == "kalimba":
        y = np.sin(2 * np.pi * f * t) * np.exp(-t * 5) + 0.3 * np.sin(2 * np.pi * f * 6.1 * t) * np.exp(-t * 30)
    else:  # chip_pulse
        y = np.sign(np.sin(2 * np.pi * f * t)) * 0.35 + 0.15 * np.sign(np.sin(2 * np.pi * f * 2 * t))
        y *= _env(n, 0.002, 0.08, 0.5, min(0.08, dur / 3))
    y = y.astype(np.float32)
    y *= _env(n, 0.003, 0.0, 1.0, min(0.03, dur / 4))
    return y * vel


def pad_tone(kind: str, notes: list[int], dur: float) -> np.ndarray:
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float32) / SR
    y = np.zeros(n, dtype=np.float32)
    for m in notes:
        f = midi_hz(m)
        if kind == "string_pad":
            y += sum(np.sin(2 * np.pi * f * k * t * d) / k for k in (1, 2, 3) for d in (0.997, 1.003)) * 0.3
        elif kind == "hollow_pad":
            y += (np.sin(2 * np.pi * f * t) + 0.3 * np.sin(2 * np.pi * f * 3 * t)) * 0.5
        else:
            y += np.sin(2 * np.pi * f * t) * 0.6 + 0.2 * np.sin(2 * np.pi * f * 2 * t)
    y *= _env(n, min(0.4, dur / 3), 0.0, 1.0, min(0.5, dur / 3))
    return y / max(1, len(notes))


def noise_burst(dur: float, decay: float, seed: int, hp: bool = True) -> np.ndarray:
    n = int(dur * SR)
    r = np.random.default_rng(seed).standard_normal(n).astype(np.float32)
    if hp:
        r = np.diff(r, prepend=0)
    t = np.arange(n) / SR
    return r * np.exp(-t * decay).astype(np.float32)


def kick(seed: int) -> np.ndarray:
    n = int(0.25 * SR)
    t = np.arange(n) / SR
    f = 50 + 90 * np.exp(-t * 30)
    ph = 2 * np.pi * np.cumsum(f) / SR
    return (np.sin(ph) * np.exp(-t * 12)).astype(np.float32)


def add(buf: np.ndarray, sig: np.ndarray, t0: float, gain_l: float, gain_r: float):
    i = int(t0 * SR)
    if i >= buf.shape[0] or i < 0:
        return
    j = min(buf.shape[0], i + len(sig))
    buf[i:j, 0] += sig[: j - i] * gain_l
    buf[i:j, 1] += sig[: j - i] * gain_r


def chord_notes(song: dict, degree: int, octave: int = 0) -> list[int]:
    sc, root = song["scale"], song["root"]
    deg = len(sc)
    return [root + 12 * ((degree + k) // deg + octave) + sc[(degree + k) % deg] for k in (0, 2, 4)]


def render_track(song: dict, total_s: float, bounces: list, escapes: list, final_t: float, seed: int) -> np.ndarray:
    """Build a stereo float32 track. bounces = [(t, color, ring)], escapes = [{t, ring}]."""
    n = int(round(total_s * SR))
    buf = np.zeros((n, 2), dtype=np.float32)
    beat = 60.0 / song["tempo"]
    bar = beat * 4
    prog = song["progression"]
    # pad + bass following the progression, quiet, all the way through
    t = 0.0
    k = 0
    while t < total_s:
        deg = prog[k % len(prog)]
        dur = min(bar, total_s - t)
        if dur > 0.05:
            pad = pad_tone(song["pad"], chord_notes(song, deg, -1), dur + 0.3)
            add(buf, pad, t, 0.10, 0.10)
            bass = tone("pluck", chord_notes(song, deg, -2)[0], min(bar, dur), 0.9)
            add(buf, bass, t, 0.16, 0.16)
            add(buf, tone("pluck", chord_notes(song, deg, -2)[0], min(beat * 2, dur), 0.6), t + 2 * beat, 0.10, 0.10)
        t += bar
        k += 1
    # soft pulse: kick on beats 1 & 3, hats on off-beats (until the finale)
    kk = kick(seed)
    hh = noise_burst(0.05, 80, seed + 1)
    bt = 0.0
    i = 0
    while bt < min(final_t, total_s):
        if i % 2 == 0:
            add(buf, kk, bt, 0.22, 0.22)
        add(buf, hh, bt + beat / 2, 0.025, 0.035)
        bt += beat
        i += 1
    # bounce notes = the melody, one note per bounce
    mel = song["melody"]
    last_t = -1.0
    idx = 0
    for (bt, color, ring) in bounces:
        if bt > total_s - 0.2 or bt - last_t < 0.075:
            continue
        last_t = bt
        p = mel[idx % len(mel)]
        idx += 1
        pan = 0.5 + 0.25 * math.sin(idx * 0.7)
        add(buf, tone(song["timbre"], p, 0.45, 0.55), bt, 0.32 * (1 - pan) * 2, 0.32 * pan * 2)
    # ring-break stingers: quick up-arpeggio of the current chord + shimmer
    for ev in escapes:
        et = ev["t"]
        bar_i = int(et // bar)
        deg = prog[bar_i % len(prog)]
        for j, m in enumerate(chord_notes(song, deg, 1)):
            add(buf, tone(song["timbre"], m, 0.35, 0.45), et + j * 0.045, 0.22, 0.22)
        add(buf, noise_burst(0.35, 14, seed + int(et * 100)), et, 0.05, 0.05)
    # finale: big chord + rising arpeggio + swell
    deg0 = prog[0]
    for j, m in enumerate(chord_notes(song, deg0, 0) + chord_notes(song, deg0, 1) + [chord_notes(song, deg0, 2)[0]]):
        add(buf, tone(song["timbre"], m, 1.4, 0.5), final_t + j * 0.07, 0.25, 0.25)
    add(buf, pad_tone(song["pad"], chord_notes(song, deg0, 0), max(1.0, total_s - final_t)), final_t, 0.25, 0.25)
    add(buf, noise_burst(1.5, 2.2, seed + 7), final_t, 0.04, 0.04)
    # final fade
    fade = int(0.6 * SR)
    buf[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)[:, None]
    return buf


# ------------------------------------------------------------------ mastering
def true_peak_db(x: np.ndarray) -> float:
    from scipy.signal import resample_poly
    up = resample_poly(x, 4, 1, axis=0)
    return 20 * math.log10(max(1e-9, float(np.max(np.abs(up)))))


def limiter(x: np.ndarray, ceiling_db: float = -1.6) -> np.ndarray:
    """Look-ahead peak limiter on the 4x oversampled signal (true-peak aware)."""
    from scipy.ndimage import minimum_filter1d, uniform_filter1d
    from scipy.signal import resample_poly
    ceil = 10 ** (ceiling_db / 20)
    up = resample_poly(x, 4, 1, axis=0)
    peak = np.max(np.abs(up), axis=1)
    peak = peak.reshape(-1, 4).max(axis=1)[: x.shape[0]]
    if len(peak) < x.shape[0]:
        peak = np.pad(peak, (0, x.shape[0] - len(peak)), constant_values=0)
    g = np.minimum(1.0, ceil / np.maximum(peak, 1e-9))
    look = int(0.003 * SR)
    g = minimum_filter1d(g, size=2 * look + 1)
    g = uniform_filter1d(g, size=look)  # smooth attack
    # release: let gain recover slowly
    rel = math.exp(-1.0 / (0.08 * SR))
    out = np.empty_like(g)
    cur = 1.0
    for i in range(len(g)):  # simple one-pole release (fast enough at 2.8M samples? use numba-free trick)
        gi = g[i]
        cur = gi if gi < cur else gi + (cur - gi) * rel
        out[i] = cur
    return (x * out[:, None]).astype(np.float32)


def master(x: np.ndarray, target_lufs: float = -14.0, tp_ceiling: float = -1.5) -> tuple[np.ndarray, float, float]:
    import pyloudnorm as pyln
    meter = pyln.Meter(SR)
    for _ in range(4):
        lufs = meter.integrated_loudness(x.astype(np.float64))
        x = (x * 10 ** ((target_lufs - lufs) / 20)).astype(np.float32)
        if true_peak_db(x) > tp_ceiling:
            x = limiter(x, tp_ceiling - 0.2)
        lufs = meter.integrated_loudness(x.astype(np.float64))
        if abs(lufs - target_lufs) < 0.3 and true_peak_db(x) <= tp_ceiling:
            break
    return x, meter.integrated_loudness(x.astype(np.float64)), true_peak_db(x)
