"""Continuous synthesized score + auto SFX for a part (all sound made in code -> copyright-free).
  python3 music.py PART_DIR        -> out/bed.wav (music), out/fx.wav (sfx), out/sections.json (for the mix check)
part.yaml `music:` (all optional):
  bpm: 100
  ostinato: pluck | santoor | marimba | piano      (always-on soft pattern)
  drums: kit | dhol | none
  bars_per_chord: 2
  sections:                     # each runs until the next `from`
    - {from: 0, chords: [Dm, Bb], level: 0}        # level 0 calm, 1 pulse, 2 driving, 3 full, warm = resolve (no drums)
    - {from: "every", chords: [Dm, Bb, C, A], level: 2}
  quiet: [["wrong-1.0", "wrong"]]                  # music nearly drops out, reverse swell into the end
  hits: [{at: wrong, type: braam}, {at: "hidden", type: boom, chord: Bb}]
        # types: braam boom sub riser(ends at `at`, dur) reverse(ends at `at`) drop(big resolve) tom chime stamp whoosh
  sfx: auto | off              # auto = SFX from the shots (whoosh on whips, paper on docs, marker on highlights, ...)"""
import json, math, os, sys
import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt, fftconvolve
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

SR = 48000
rng = np.random.default_rng(31)
NOTE = {"C": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3, "E": 4, "F": 5, "F#": 6, "Gb": 6, "G": 7, "G#": 8, "Ab": 8,
        "A": 9, "A#": 10, "Bb": 10, "B": 11}


def midi(n):
    return 440.0 * 2 ** ((n - 69) / 12)


def nf(name):
    p, o = name[:-1], int(name[-1])
    return midi(12 * (o + 1) + NOTE[p])


def chord_notes(ch):
    """'Dm' -> ['D','F','A'] pitch classes; 'D' major; 'Dsus' sus4"""
    root = ch[:2] if len(ch) > 1 and ch[1] in "b#" else ch[:1]
    q = ch[len(root):]
    r = NOTE[root]
    iv = [0, 3, 7] if q.startswith("m") else [0, 5, 7] if q.startswith("sus") else [0, 4, 7]
    names = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
    return [names[(r + i) % 12] for i in iv]


def tt(n):
    return np.arange(n) / SR


def lp(x, fc, order=2):
    return sosfilt(butter(order, min(fc, SR / 2 - 100), "low", fs=SR, output="sos"), x)


def hp(x, fc, order=2):
    return sosfilt(butter(order, fc, "high", fs=SR, output="sos"), x)


def bp(x, lo, hi, order=2):
    return sosfilt(butter(order, [lo, hi], "band", fs=SR, output="sos"), x)


def sweep_lp(x, cut):
    grid = np.geomspace(60, 16000, 22)
    c = np.clip(np.broadcast_to(cut, x.shape) if np.ndim(cut) else np.full(len(x), cut), grid[0], grid[-1])
    pos = np.interp(np.log(c), np.log(grid), np.arange(len(grid)))
    lo = np.floor(pos).astype(int)
    fr = pos - lo
    hi_i = np.minimum(lo + 1, len(grid) - 1)
    y = np.zeros_like(x)
    for i in np.unique(np.concatenate([lo, hi_i])):
        w = np.where(lo == i, 1 - fr, 0) + np.where(hi_i == i, fr, 0)
        if w.max() > 0:
            y += w * lp(x, grid[i])
    return y


def sweep_bp(x, centre, q=2.0):
    grid = np.geomspace(80, 13000, 26)
    c = np.clip(centre, grid[0], grid[-1])
    pos = np.interp(np.log(c), np.log(grid), np.arange(len(grid)))
    lo = np.floor(pos).astype(int)
    fr = pos - lo
    hi_i = np.minimum(lo + 1, len(grid) - 1)
    y = np.zeros_like(x)
    for i in np.unique(np.concatenate([lo, hi_i])):
        w = np.where(lo == i, 1 - fr, 0) + np.where(hi_i == i, fr, 0)
        if w.max() > 0:
            g = grid[i]
            y += w * bp(x, g / (1 + 1 / (2 * q)), g * (1 + 1 / (2 * q)))
    return y


def saw(f, n, phase=0.0):
    return 2 * ((phase + f * tt(n)) % 1.0) - 1


class Bus:
    def __init__(self, n):
        self.x = np.zeros((2, n))
        self.n = n

    def add(self, sig, start, gain=1.0, pan=0.0):
        s = int(start * SR)
        if s >= self.n:
            return
        if sig.ndim == 1:
            l, r = np.cos((pan + 1) * np.pi / 4), np.sin((pan + 1) * np.pi / 4)
            sig = np.vstack([sig * l * 1.414, sig * r * 1.414])
        if s < 0:
            sig = sig[:, -s:]
            s = 0
        e = min(self.n, s + sig.shape[1])
        self.x[:, s:e] += gain * sig[:, :e - s]


# ------------------------------------------------------------------ instruments
def kick(g=1.0):
    n = int(0.6 * SR)
    t = tt(n)
    s = np.sin(2 * np.pi * np.cumsum(45 + 110 * np.exp(-t * 28)) / SR) * np.exp(-t * 6)
    s += 0.3 * hp(rng.standard_normal(n), 2500) * np.exp(-t * 250)
    return np.tanh(1.8 * s) * 0.8 * g


def snare(g=1.0):
    n = int(0.4 * SR)
    t = tt(n)
    s = bp(rng.standard_normal(n), 1200, 8000) * np.exp(-t * 18) * 0.7 + np.sin(2 * np.pi * 190 * t) * np.exp(-t * 25) * 0.6
    return s * 0.6 * g


def tom(f=90, g=1.0):
    n = int(0.9 * SR)
    t = tt(n)
    s = np.sin(2 * np.pi * np.cumsum(f * (1 + 0.6 * np.exp(-t * 20))) / SR) * np.exp(-t * 5)
    s += 0.25 * lp(rng.standard_normal(n), 1500) * np.exp(-t * 30)
    return np.tanh(1.5 * s) * 0.7 * g


def hat(g=1.0, open_=False):
    n = int((0.25 if open_ else 0.06) * SR)
    return hp(rng.standard_normal(n), 7000) * np.exp(-tt(n) * (14 if open_ else 70)) * 0.25 * g


def dhol(low=True, g=1.0):
    """dhol: bass head (pitched boom) / treble slap"""
    n = int(0.7 * SR)
    t = tt(n)
    if low:
        s = np.sin(2 * np.pi * np.cumsum(70 + 60 * np.exp(-t * 30)) / SR) * np.exp(-t * 7)
        s += 0.2 * lp(rng.standard_normal(n), 600) * np.exp(-t * 40)
        return np.tanh(1.6 * s) * 0.8 * g
    s = bp(rng.standard_normal(n), 700, 5000) * np.exp(-t * 40) * 0.6 + np.sin(2 * np.pi * 380 * t) * np.exp(-t * 35) * 0.5
    return s * 0.6 * g


def pluck(f, g=1.0, dur=0.35, bright=1.0):
    n = int(dur * SR)
    t = tt(n)
    s = sum(saw(f * d, n, rng.random()) for d in (0.997, 1.0, 1.004)) / 3
    s = sweep_lp(s, 300 + 3200 * bright * np.exp(-t * 22))
    return s * np.exp(-t * 9) * np.minimum(1, t / 0.002) * g


def santoor(f, g=1.0, dur=1.2, bright=1.0):
    """hammered dulcimer-like: bright inharmonic partials, fast attack, slight double-strike shimmer"""
    n = int(dur * SR)
    t = tt(n)
    s = np.zeros(n)
    for k, a in enumerate([1, 0.55, 0.35, 0.22, 0.12], start=1):
        fk = f * k * (1 + 0.0009 * k * k)
        s += a * (np.sin(2 * np.pi * fk * t) + 0.6 * np.sin(2 * np.pi * fk * 1.0015 * t)) * np.exp(-t * (2.2 + 1.4 * k))
    s += 0.15 * hp(rng.standard_normal(n), 3000) * np.exp(-t * 200) * bright
    return s * np.minimum(1, t / 0.0015) * 0.35 * g


def marimba(f, g=1.0, dur=1.6, bright=1.0):
    n = int(dur * SR)
    t = tt(n)
    s = np.sin(2 * np.pi * f * t) * np.exp(-t * 3.2) + 0.35 * np.sin(2 * np.pi * f * 3.93 * t) * np.exp(-t * 9)
    s += 0.25 * lp(rng.standard_normal(n), 900) * np.exp(-t * 120)
    return lp(s * np.minimum(1, t / 0.004), 2200) * g


def piano(f, g=1.0, dur=3.0, bright=1.0):
    n = int(dur * SR)
    t = tt(n)
    s = sum(a * np.sin(2 * np.pi * f * k * t) * np.exp(-t * (2.2 + 1.2 * k)) for k, a in enumerate([1, 0.4, 0.18, 0.08], 1))
    return lp(s * np.minimum(1, t / 0.006), 1500 + 1500 * bright) * g


def braam(names, dur=3.0, g=1.0):
    n = int(dur * SR)
    t = tt(n)
    s = sum(saw(nf(nm) * 2 ** (c / 1200), n, rng.random()) for nm in names for c in (-9, 0, 9)) / (len(names) * 3)
    s = np.tanh(2.2 * sweep_lp(s, 150 + 1600 * np.exp(-t * 2.2) * np.minimum(1, t / 0.06)))
    return s * np.minimum(1, t / 0.04) * np.exp(-t * 0.9) * g


def riser(dur, g=1.0):
    n = int(dur * SR)
    x = tt(n) / dur
    s = sweep_bp(rng.standard_normal(n), 300 * (25 ** x)) * 1.5 + 0.3 * np.sin(2 * np.pi * np.cumsum(120 * (8 ** x)) / SR)
    return s * x ** 2.2 * g


def sub_hit(g=1.0):
    n = int(3.0 * SR)
    t = tt(n)
    return np.sin(2 * np.pi * np.cumsum(32 + 40 * np.exp(-t * 4)) / SR) * np.exp(-t * 1.2) * g


def boom(g=1.0):
    n = int(4.0 * SR)
    t = tt(n)
    s = np.sin(2 * np.pi * np.cumsum(28 + 70 * np.exp(-t * 6)) / SR) * np.exp(-t * 1.1)
    s += 0.6 * lp(rng.standard_normal(n), 220) * np.exp(-t * 5) + 0.25 * lp(rng.standard_normal(n), 5000) * np.exp(-t * 30)
    return np.tanh(1.4 * s * np.minimum(1, t / 0.002)) * g


def reverse_swell(dur, g=1.0, root="D"):
    n = int(dur * SR)
    t = tt(n)
    tail = lp(rng.standard_normal(n), 2500) * np.exp(-t * 3.5)
    tone = sum(np.sin(2 * np.pi * nf(p) * t) for p in (root + "3", root + "4")) * np.exp(-t * 2.5) * 0.3
    return (tail + tone)[::-1] * g


def chime(f=1760, g=1.0):
    n = int(1.6 * SR)
    t = tt(n)
    s = np.sin(2 * np.pi * f * t) * np.exp(-t * 5) + 0.5 * np.sin(2 * np.pi * f * 1.5 * t) * np.exp(-t * 7)
    return s * np.minimum(1, t / 0.003) * 0.3 * g


def whoosh(dur=0.6, g=1.0):
    n = int(dur * SR)
    x = tt(n) / dur
    return sweep_bp(rng.standard_normal(n), 400 * (12 ** x), q=1.5) * np.sin(np.pi * x) ** 2 * 2.5 * g


def paper(dur=0.55, g=1.0):
    n = int(dur * SR)
    x = tt(n) / dur
    s = bp(rng.standard_normal(n), 900, 7000) * np.sin(np.pi * x) ** 1.6 + 0.6 * lp(rng.standard_normal(n), 500) * np.sin(np.pi * x)
    return s * 0.25 * g


def marker(dur=0.4, g=1.0):
    n = int(dur * SR)
    t = tt(n)
    s = bp(rng.standard_normal(n), 2200, 6500) * (0.6 + 0.4 * np.sin(2 * np.pi * 6 * t) ** 2)
    return s * np.minimum(1, t / 0.03) * np.minimum(1, (dur - t) / 0.05) * 0.12 * g


def stamp_snd(g=1.0):
    n = int(0.6 * SR)
    t = tt(n)
    s = lp(rng.standard_normal(n), 1000) * np.exp(-t * 38) + np.sin(2 * np.pi * (85 + 60 * np.exp(-t * 30)) * t) * np.exp(-t * 16)
    return np.tanh(1.6 * s) * 0.5 * g


def tick(g=1.0):
    n = int(0.05 * SR)
    t = tt(n)
    return (np.sin(2 * np.pi * 2600 * t) * np.exp(-t * 300) + 0.5 * hp(rng.standard_normal(n), 3000) * np.exp(-t * 500)) * 0.2 * g


def zap(dur=0.45, g=1.0):
    n = int(dur * SR)
    t = tt(n)
    s = np.sin(2 * np.pi * np.cumsum(300 + 2200 * (t / dur) ** 2) / SR) * np.sin(np.pi * t / dur) * 0.2
    return (s + 0.15 * bp(rng.standard_normal(n), 2000, 7000) * np.sin(np.pi * t / dur)) * g


def shimmer(dur=1.5, g=1.0, notes=("D5", "A5", "D6")):
    n = int(dur * SR)
    t = tt(n)
    s = sum(np.sin(2 * np.pi * nf(p) * t + rng.random() * 6) for p in notes)
    return s * np.minimum(1, t / 0.3) * np.exp(-t * 1.2) * 0.1 * g


def reverb_ir(rt=2.6, n_sec=3.0):
    n = int(n_sec * SR)
    t = tt(n)
    ir = np.vstack([lp(rng.standard_normal(n), 5500) * np.exp(-6.9 * t / rt) for _ in range(2)])
    ir[:, :int(0.02 * SR)] = 0
    return ir / np.sqrt((ir ** 2).sum(axis=1, keepdims=True))


OST = dict(pluck=pluck, santoor=santoor, marimba=marimba, piano=piano)


# ------------------------------------------------------------------ build
def build(part_dir):
    import render
    P = render.load(part_dir, (960, 540))
    R = lambda a: render.TL.resolve(a, P["words"], None, 0.0) if not (isinstance(a, str) and a.startswith("shot:")) else P["B"][int(a[5:])]
    m = P["spec"].get("music", {}) or {}
    DUR = P["dur"]
    N = int(DUR * SR) + SR
    bed, verb, fx = Bus(N), Bus(N), Bus(N)
    bpm = m.get("bpm", 100)
    BEAT = 60 / bpm
    secs = m.get("sections") or [{"from": 0, "chords": ["Dm", "Bb", "C", "A"], "level": 1}]
    S = []
    for i, s in enumerate(secs):
        t0 = 0.0 if i == 0 else R(s["from"])
        t1 = R(secs[i + 1]["from"]) if i + 1 < len(secs) else DUR
        S.append((t0, t1, s.get("chords", ["Dm"]), s.get("level", 1)))
    quiet = [(R(a), R(b)) for a, b in m.get("quiet", [])]
    bars = m.get("bars_per_chord", 2)

    def chord_at(t):
        for t0, t1, ch, lv in S:
            if t0 <= t < t1:
                k = int((t - t0) / (BEAT * 4 * bars)) % len(ch)
                return chord_notes(ch[k]), lv
        return chord_notes(S[-1][2][-1]), S[-1][3]

    def silent(t):
        return any(a <= t < b for a, b in quiet)

    # pad + sub drone, re-voiced per chord (crossfaded 0.3 s)
    pad = np.zeros(N)
    sub = np.zeros(N)
    t = 0.0
    while t < DUR + 0.5:
        ch, lv = chord_at(t)
        seg = BEAT * 4 * bars
        for t0, t1, _, _ in S:
            if t0 > t + 1e-3:
                seg = min(seg, t0 - t)
                break
        seg = max(seg, 0.25)
        n = int((seg + 0.3) * SR)
        x = np.zeros(n)
        for nm, o in zip(ch, (2, 3, 3)):
            for c in (-6, 6):
                x += saw(nf(nm + str(o)) * 2 ** (c / 1200), n, rng.random())
        env = np.minimum(1, tt(n) / 0.3) * np.minimum(1, (n / SR - tt(n)) / 0.3)
        i0 = int(t * SR)
        e = min(N, i0 + n)
        pad[i0:e] += (x / 6 * env)[:e - i0]
        sub[i0:e] += (np.sin(2 * np.pi * nf(ch[0] + "1") * tt(n)) * env)[:e - i0]
        t += seg
    lvl_curve = np.interp(tt(N), [s[0] for s in S] + [DUR + 1], [{0: 0.0, 1: 0.35, 2: 0.7, 3: 1.0, "warm": 0.5}.get(s[3], 0.5) for s in S] + [0.5])
    pad = sweep_lp(pad, 250 + 900 * lvl_curve)
    bed.x += np.vstack([pad, np.roll(pad, 240)]) * 0.42
    bed.x += np.vstack([sub, sub]) * 0.28

    # always-on ostinato + groove per level
    ost = OST.get(m.get("ostinato", "pluck"), pluck)
    drums = m.get("drums", "kit")
    k, t = 0, 0.0
    while t < DUR - 0.05:
        if not silent(t):
            ch, lv = chord_at(t)
            warm = lv == "warm"
            L = 0 if warm else lv
            sixteenth = L >= 2
            step = BEAT / 4 if sixteenth else BEAT / 2
            if (k % 2 == 0) or sixteenth:
                pat = [0, 1, 2, 1, 0, 2, 1, 2]
                j = (k // (1 if sixteenth else 2)) % 8
                nm = ch[pat[j]] + str(4 if ost in (santoor, marimba) else 3 + (1 if j == 5 else 0))
                acc = 1.0 if j % 4 == 0 else 0.65
                g = (0.18 + 0.05 * L) * acc * (0.8 if warm else 1)
                sig = ost(nf(nm), g, 0.9 if ost is not pluck else 0.3, 0.4 + 0.2 * L)
                pan = 0.35 if j % 2 else -0.35
                bed.add(sig, t, 1.0, pan)
                verb.add(sig, t, 0.3, pan)
            pos = int(round(t / (BEAT / 2))) % 8 if k % 2 == 0 else -1
            if pos >= 0 and not warm and drums != "none" and L >= 1:
                if drums == "dhol":
                    if pos in (0, 3, 4, 6) or (L >= 2 and pos == 7):
                        bed.add(dhol(True, 0.6 + 0.15 * L), t)
                    if pos in (2, 5, 6) or (L >= 3 and pos % 2):
                        bed.add(dhol(False, 0.45 + 0.1 * L), t, 1.0, 0.2)
                else:
                    if pos in ((0, 4) if L == 1 else (0, 3, 4, 6)):
                        bed.add(kick(0.7 + 0.1 * L), t)
                    if L >= 2 and pos in (2, 6):
                        bed.add(snare(0.8), t, 1.0, -0.05)
                        verb.add(snare(0.5), t, 0.35)
                    bed.add(hat(0.8 if pos % 2 else 1.0), t, 1.0, 0.35)
                    if L >= 3 and pos == 7:
                        bed.add(tom(110, 0.6), t, 1.0, -0.3)
                if L >= 2:
                    bed.add(lp(pluck(nf(ch[0] + "1"), 0.5, 0.28, 0.25), 400), t)
            if warm and pos == 0:
                for j, nm in enumerate(ch):
                    p_ = piano(nf(nm + "4"), 0.16)
                    bed.add(p_, t + 0.09 * j, 1.0, (j - 1) * 0.3)
                    verb.add(p_, t + 0.09 * j, 0.4)
        t += BEAT / 4
        k += 1
    # quiet beats: carve the bed, reverse swell into the end
    gate = np.ones(N)
    for a, b in quiet:
        i0, i1 = int(a * SR), int(b * SR)
        f = int(0.08 * SR)
        gate[i0:i1] = 0.06
        gate[max(0, i0 - f):i0] = np.linspace(1, 0.06, min(f, i0))
        gate[i1:i1 + f] = np.linspace(0.06, 1, len(gate[i1:i1 + f]))
        root = chord_at(b)[0][0]
        fx.add(reverse_swell(min(2.0, b - a + 0.2), 0.45, root), b - min(2.0, b - a + 0.2))
    # hits
    for h in m.get("hits", []):
        at, ty = R(h["at"]), h.get("type", "braam")
        ch = chord_notes(h["chord"]) if h.get("chord") else chord_at(at + 0.01)[0]
        if ty == "braam":
            bed.add(braam([ch[0] + "1", ch[0] + "2", ch[2] + "2"], 3.0, 0.55), at)
            bed.add(sub_hit(0.5), at)
        elif ty == "boom":
            fx.add(boom(0.35), at)
        elif ty == "sub":
            bed.add(sub_hit(0.7), at)
        elif ty == "riser":
            d = h.get("dur", 1.6)
            bed.add(riser(d, 0.5), at - d)
        elif ty == "reverse":
            fx.add(reverse_swell(h.get("dur", 1.8), 0.45, ch[0]), at - h.get("dur", 1.8))
        elif ty == "drop":
            bed.add(kick(1.2), at)
            bed.add(sub_hit(1.0), at)
            bed.add(braam([ch[0] + "1", ch[0] + "2", ch[1] + "2", ch[2] + "2"], 3.5, 0.6), at)
            for j, nm in enumerate(ch + [ch[0]]):
                bed.add(piano(nf(nm + ("5" if j == 3 else "4")), 0.2), at + 0.05 + 0.09 * j, 1.0, (j - 1.5) * 0.2)
        elif ty == "tom":
            bed.add(tom(70, 0.8), at)
            bed.add(tom(55, 0.8), at + 0.2)
        elif ty == "chime":
            fx.add(chime(1760, 0.9), at)
        elif ty == "stamp":
            fx.add(stamp_snd(1.0), at)
        elif ty == "whoosh":
            fx.add(whoosh(0.6, 0.3), at - 0.35)
    if m.get("sfx", "auto") != "off":
        auto_sfx(P, fx)
    # render
    ir = reverb_ir()
    wet = np.vstack([fftconvolve(verb.x[c], ir[c])[:N] for c in range(2)])
    music = (bed.x + wet * 0.4) * gate[None, :]
    music *= np.interp(tt(N), [0, 0.4, DUR - 0.5, DUR, DUR + 1], [0, 1, 1, 0, 0])[None, :]
    music = np.tanh(music * 1.1) / 1.1
    fxx = fx.x + wet * 0.03
    music = music / max(np.abs(music).max(), 1e-6) * 0.5
    fxx = fxx / max(np.abs(fxx).max(), 1e-6) * 0.5
    end = int(DUR * SR)
    out = os.path.join(P["dir"], "out")
    sf.write(os.path.join(out, "bed.wav"), music[:, :end].T, SR, subtype="PCM_24")
    sf.write(os.path.join(out, "fx.wav"), fxx[:, :end].T, SR, subtype="PCM_24")
    json.dump([[round(a, 2), round(b, 2), str(lv)] for a, b, _, lv in S], open(os.path.join(out, "sections.json"), "w"))
    print("bed.wav + fx.wav written,", f"{DUR:.1f}s,", len(S), "sections,", len(quiet), "quiet beats")


def auto_sfx(P, fx):
    B = P["B"]
    R = lambda a, sh: render.TL.resolve(a, P["words"], sh)
    import render
    for k, s in enumerate(P["shots"]):
        t0, t1 = B[k], B[k + 1]
        tr = s.get("tr", "cut")
        if tr == "whip":
            fx.add(whoosh(0.5, 0.3), t0 - 0.3)
        elif tr == "flash":
            fx.add(whoosh(0.35, 0.15), t0 - 0.2)
            fx.add(chime(2093, 0.25), t0)
        elif tr in ("ink", "xfade"):
            fx.add(reverse_swell(0.6, 0.15), t0 - 0.45)
        ty = s.get("type", "photo")
        if ty == "doc":
            fx.add(paper(0.55, 1.0), t0 - 0.05, 1.0, 0.3)
            for h in s.get("hl", []):
                fx.add(marker(h[5] if len(h) > 5 else 0.5), R(h[4], (t0, t1)))
        elif ty == "cards":
            for j, it in enumerate(s["items"]):
                fx.add(paper(0.4, 0.7), R(it.get("at"), (t0, t1)) if it.get("at") else t0 + 0.3 * j, 1.0, (-0.4, 0.0, 0.4)[j % 3])
        elif ty in ("title", "endcard"):
            fx.add(chime(2637, 0.7), t0 + 0.15)
        elif ty == "map":
            for tr_ in s.get("trails", []):
                fx.add(zap(0.5, 0.8), R(tr_.get("at"), (t0, t1)) if tr_.get("at") else t0 + 0.2)
        elif ty == "counter":
            _ticks(fx, R(s.get("at"), (t0, t1)) if s.get("at") else t0 + 0.2, R(s.get("until"), (t0, t1)) if s.get("until") else None)
        for L in s.get("layers", []):
            lt = L["type"]
            at = R(L.get("at"), (t0, t1)) if L.get("at") is not None else t0 + 0.2
            if lt == "stamp":
                fx.add(stamp_snd(1.1), at)
            elif lt == "pop":
                fx.add(stamp_snd(0.35), at)
            elif lt == "punch":
                fx.add(boom(0.18), at)
            elif lt == "slash":
                fx.add(whoosh(0.25, 0.35), at - 0.1)
                fx.add(stamp_snd(0.3), at + 0.1)
            elif lt == "route":
                fx.add(zap(0.5, 0.7), at)
            elif lt in ("outline", "grid", "ticks"):
                fx.add(shimmer(1.2, 0.8), at)
            elif lt == "counter":
                _ticks(fx, at, R(L.get("until"), (t0, t1)) if L.get("until") else None)
            elif lt == "sweep":
                fx.add(shimmer(0.8, 0.6, ("A5", "E6")), at)


def _ticks(fx, ta, tb):
    tb = tb or ta + 1.2
    t, j = ta, 0
    while t < tb:
        fx.add(tick(0.8), t, 1.0, 0.25 if j % 2 else -0.25)
        t += 0.06 + 0.12 * ((t - ta) / max(0.1, tb - ta)) ** 2
        j += 1


if __name__ == "__main__":
    build(sys.argv[1])
