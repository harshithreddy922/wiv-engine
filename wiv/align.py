"""Word timings from the voice recording + the EXACT script text (forced alignment, pocketsphinx).
  python3 align.py PART_DIR [--script script.txt] [--voice voice.mp3]  -> PART_DIR/words.json  [[word, start, end], ...]
Script cleanup: lines starting with Text:/Visual:/Beat/Final shot:/End card/Cue:/# and anything in [ ] or ( ) are
editing cues, not spoken.  Numbers -> words (1976 -> nineteen seventy six, 1.5 -> one point five, 40% -> forty percent,
₹ dropped).  Unknown words (Indian names etc.) get phones from espeak-ng automatically; override in PART_DIR/phones.yaml
  shivaji: "SH IH V AA JH IY"
If the script differs from what he actually said, fix script.txt to match the recording (alignment needs the real words)."""
import argparse, json, os, re, subprocess, sys
import numpy as np

CUE = re.compile(r"^\s*(text|visual|visuals|beat|final shot|end card|cue|shot|on[- ]screen|sfx|music|note)\b.*$|^\s*#.*$", re.I)


def clean_script(raw):
    lines = [l for l in raw.splitlines() if l.strip() and not CUE.match(l)]
    s = " ".join(lines)
    s = re.sub(r"\[[^\]]*\]|\([^)]*\)|\{[^}]*\}", " ", s)
    return s


def numbers_to_words(s):
    from num2words import num2words
    s = s.replace("₹", " ").replace("&", " and ").replace("%", " percent ").replace("–", " ").replace("—", " ")
    s = re.sub(r"(\d),(\d)", r"\1\2", s)

    def rep(m):
        tok = m.group(0)
        try:
            if re.fullmatch(r"\d+\.\d+", tok):
                a, b = tok.split(".")
                return num2words(int(a)) + " point " + " ".join(num2words(int(c)) for c in b)
            if re.fullmatch(r"\d+(st|nd|rd|th)", tok):
                return num2words(int(tok[:-2]), to="ordinal")
            n = int(tok)
            if 1100 <= n <= 2099 and len(tok) == 4 and not (2000 <= n <= 2009):
                return num2words(n, to="year")
            return num2words(n)
        except Exception:
            return tok
    s = re.sub(r"\d+(\.\d+)?(st|nd|rd|th)?", rep, s)
    return s


def tokens(s):
    s = numbers_to_words(s).lower().replace("-", " ").replace("’", "'")
    s = re.sub(r"[^a-z' ]", " ", s)
    return [w.strip("'") for w in s.split() if w.strip("'")]


# ------------------------------------------------------------------ espeak-ng IPA -> ARPAbet for unknown words
IPA = [("tʃ", "CH"), ("dʒ", "JH"), ("aɪ", "AY"), ("aʊ", "AW"), ("ɔɪ", "OY"), ("eɪ", "EY"), ("oʊ", "OW"), ("əʊ", "OW"),
       ("ɜː", "ER"), ("ɚ", "ER"), ("ɝ", "ER"), ("iː", "IY"), ("uː", "UW"), ("ɑː", "AA"), ("ɔː", "AO"), ("ɪ", "IH"),
       ("ᵻ", "IH"), ("ɛ", "EH"), ("æ", "AE"), ("ʌ", "AH"), ("ə", "AH"), ("ɐ", "AH"), ("ʊ", "UH"), ("ɑ", "AA"), ("ɒ", "AA"),
       ("ɔ", "AO"), ("i", "IY"), ("u", "UW"), ("e", "EY"), ("o", "OW"), ("a", "AA"), ("p", "P"), ("b", "B"), ("t", "T"),
       ("d", "D"), ("k", "K"), ("ɡ", "G"), ("g", "G"), ("f", "F"), ("v", "V"), ("θ", "TH"), ("ð", "DH"), ("s", "S"),
       ("z", "Z"), ("ʃ", "SH"), ("ʒ", "ZH"), ("h", "HH"), ("x", "HH"), ("m", "M"), ("n", "N"), ("ŋ", "NG"), ("l", "L"),
       ("ɬ", "L"), ("ɹ", "R"), ("r", "R"), ("ɾ", "D"), ("w", "W"), ("j", "Y")]


def g2p(word):
    r = subprocess.run(["espeak-ng", "-q", "--ipa", "-v", "en-us", word], capture_output=True, text=True)
    ipa = re.sub(r"[ˈˌː̩\s_‿ʔ̃]", lambda m: "ː" if m.group(0) == "ː" else "", r.stdout.strip())
    out, i = [], 0
    while i < len(ipa):
        for k, v in IPA:
            if ipa.startswith(k, i):
                out.append(v)
                i += len(k)
                break
        else:
            i += 1
    return " ".join(out)


def to_raw(voice, raw):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", voice, "-ac", "1", "-ar", "16000", "-f", "s16le", raw], check=True)
    return open(raw, "rb").read()


def decoder(words, phones):
    from pocketsphinx import Decoder
    d = Decoder(samprate=16000, loglevel="FATAL")
    added = {}
    for w in sorted(set(words)):
        if d.lookup_word(w) is None:
            ph = phones.get(w) or g2p(w)
            if ph:
                d.add_word(w, ph, True)
                added[w] = ph
    return d, added


def align_chunk(d, raw, text, t_off=0.0):
    """pass 1 (word segmentation) always; pass 2 (sub-word refinement) when it works"""
    d.set_align_text(text)
    d.start_utt()
    d.process_raw(raw, full_utt=True)
    d.end_utt()
    skip = ("<sil>", "(NULL)", "<s>", "</s>", "[NOISE]")
    seg = [(s.word.split("(")[0], round(t_off + s.start_frame / 100, 3), round(t_off + (s.end_frame + 1) / 100, 3))
           for s in d.seg() if s.word not in skip]
    try:
        d.set_alignment()
        d.start_utt()
        d.process_raw(raw, full_utt=True)
        d.end_utt()
        fine = [(s.name.split("(")[0], round(t_off + s.start / 100, 3), round(t_off + (s.start + s.duration) / 100, 3))
                for s in d.get_alignment() if s.name not in skip]
        if len(fine) >= len(seg):
            return fine
    except Exception:
        pass
    if not seg:
        raise RuntimeError("no alignment")
    return seg


def silences(voice, dur):
    e = subprocess.run(["ffmpeg", "-hide_banner", "-i", voice, "-af", "silencedetect=noise=-35dB:d=0.25", "-f", "null", "-"],
                       capture_output=True, text=True).stderr
    st = [float(x) for x in re.findall(r"silence_start: ([\d.]+)", e)]
    en = [float(x) for x in re.findall(r"silence_end: ([\d.]+)", e)]
    return [(a + b) / 2 for a, b in zip(st, en) if 0.5 < (a + b) / 2 < dur - 0.5]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part")
    ap.add_argument("--script", default="script.txt")
    ap.add_argument("--voice")
    ap.add_argument("--chunk", action="store_true", help="skip the full pass, align sentence by sentence")
    a = ap.parse_args()
    P = os.path.abspath(a.part)
    voice = os.path.join(P, a.voice) if a.voice else next((os.path.join(P, f) for f in ("voice.mp3", "voice.wav", "voice.m4a")
                                                          if os.path.exists(os.path.join(P, f))), None)
    if a.voice is None:
        try:
            import yaml
            v = yaml.safe_load(open(os.path.join(P, "part.yaml"))).get("voice")
            voice = os.path.join(P, v) if v else voice
        except Exception:
            pass
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", clean_script(open(os.path.join(P, a.script)).read())) if s.strip()]
    stoks = [tokens(s) for s in sentences]
    words = [w for s in stoks for w in s]
    phones = {}
    if os.path.exists(os.path.join(P, "phones.yaml")):
        import yaml
        phones = {k.lower(): v for k, v in (yaml.safe_load(open(os.path.join(P, "phones.yaml"))) or {}).items()}
    raw = to_raw(voice, os.path.join(P, "out_voice16.raw"))
    dur = len(raw) / 32000
    d, added = decoder(words, phones)
    if added:
        print("new words (espeak phones; override in phones.yaml if timing looks off):")
        for w, ph in added.items():
            print(f"  {w}: {ph}")
    res = []
    if not a.chunk:
        try:
            res = align_chunk(d, raw, " ".join(words))
        except Exception as e:
            print("full alignment failed:", e)
    est = 0
    if len(res) < 0.9 * len(words):
        # fallback: one chunk per sentence, cut at the silence nearest each sentence boundary (by character share);
        # a sentence that still fails gets ESTIMATED word times (spread by word length) and is reported.
        sil = silences(voice, dur)
        cum = np.cumsum([sum(len(w) + 1 for w in s) for s in stoks])
        cuts = [0.0]
        for k in range(len(stoks) - 1):
            e_ = cum[k] / cum[-1] * dur
            c = min(sil, key=lambda x: abs(x - e_)) if sil else e_
            cuts.append(c if c > cuts[-1] + 0.4 and abs(c - e_) < 2.5 else e_)
        cuts.append(dur)
        res = []
        for k, g in enumerate(stoks):
            t0, t1 = cuts[k], cuts[k + 1]
            seg = raw[int(t0 * 16000) * 2:int(t1 * 16000) * 2]
            got = []
            for n in (len(g), max(1, len(g) * 2 // 3), max(1, len(g) // 2), max(1, len(g) // 3)):
                try:
                    d2, _ = decoder(g[:n], phones)
                    got = align_chunk(d2, seg, " ".join(g[:n]), t0)
                    break
                except Exception:
                    got = []
            if len(got) < len(g):
                got = got if [w for w, _, _ in got] == g[:len(got)] else []
                rest = g[len(got):]
                lens = np.array([len(w) + 1 for w in rest], float)
                pos = np.concatenate([[0], np.cumsum(lens)]) / lens.sum()
                a0, a1 = (got[-1][2] if got else t0 + 0.12), t1 - 0.15
                got += [(w, round(a0 + (a1 - a0) * pos[i], 3), round(a0 + (a1 - a0) * pos[i + 1], 3)) for i, w in enumerate(rest)]
                est += len(rest)
                print(f"  sentence {k + 1} ({t0:.1f}-{t1:.1f}s): {len(rest)} words ESTIMATED from '{rest[0]}'")
            res += got
        print(f"sentence-by-sentence alignment: {len(stoks)} sentences, {est} words estimated")
    os.remove(os.path.join(P, "out_voice16.raw"))
    json.dump(res, open(os.path.join(P, "words.json"), "w"))
    cov = len(res) / max(1, len(words))
    print(f"aligned {len(res)}/{len(words)} words ({cov:.0%}), last word ends {res[-1][2] if res else 0:.2f}s of {dur:.2f}s")
    if est:
        print(f"NOTE: {est} words have estimated times - check stills at those cues or fix phones.yaml / script.txt")
    if cov < 0.95:
        print("WARNING: low coverage - check script.txt matches what was said")
    print(" ".join(f"{w}:{s:.2f}" for w, s, e in res))


if __name__ == "__main__":
    main()
