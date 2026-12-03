"""Word-anchored timing.  Anchor syntax (used everywhere in part.yaml):
  3.2            absolute seconds
  "greedy"       start of first 'greedy'      (layers get a 0.12 s lead, shot cuts 0.05 s)
  "bank#2"       2nd occurrence
  "el nino"      a phrase (first word's start); "el nino#2" also works
  "greedy+0.3"   explicit offset from the word start (no automatic lead)
  "greedy.end"   end of the word (offset allowed: "greedy.end+0.1")
  "+0.5"         relative to the current shot start;  "end-0.4"  relative to the current shot end
"""
import json, re

LEAD_LAYER = 0.12
LEAD_CUT = 0.05


class Words:
    def __init__(self, path):
        raw = json.load(open(path))
        self.w = [(str(a[0]).split("(")[0].lower(), float(a[1]), float(a[2]) if len(a) > 2 else float(a[1]) + 0.3) for a in raw]

    def find(self, phrase, n=1):
        toks = phrase.lower().split()
        k = 0
        for i in range(len(self.w) - len(toks) + 1):
            if all(self.w[i + j][0] == toks[j] for j in range(len(toks))):
                k += 1
                if k == n:
                    return self.w[i][1], self.w[i + len(toks) - 1][2]
        have = sum(1 for x in self.w if x[0] == toks[0])
        raise KeyError(f"anchor '{phrase}#{n}' not found ({have} occurrence(s) of '{toks[0]}')")

    def end(self):
        return self.w[-1][2] if self.w else 0.0


_RX = re.compile(r"^(?P<w>[^#+\-]+?)(?:#(?P<n>\d+))?(?P<e>\.end)?(?P<off>[+\-]\d*\.?\d+)?$")


def resolve(a, words, shot=None, lead=LEAD_LAYER):
    """-> seconds.  shot=(t0,t1) for relative anchors"""
    if a is None:
        return None
    if isinstance(a, (int, float)):
        return float(a)
    s = str(a).strip()
    try:
        return float(s)
    except ValueError:
        pass
    if s.startswith("+") or s.startswith("-"):
        return (shot[0] if shot else 0.0) + float(s)
    if re.match(r"^end([+\-]|$)", s):
        off = float(s[3:]) if len(s) > 3 else 0.0
        return (shot[1] if shot else words.end()) + off
    m = _RX.match(s)
    if not m:
        raise ValueError(f"bad anchor {a!r}")
    t0, t1 = words.find(m.group("w").strip(), int(m.group("n") or 1))
    base = t1 if m.group("e") else t0
    if m.group("off"):
        return base + float(m.group("off"))
    return base - lead if not m.group("e") else base


def check_repeats(words, anchors):
    """list every occurrence of repeated anchor words so the right #n gets used"""
    out, seen = [], set()
    for a in anchors:
        if not isinstance(a, str):
            continue
        m = _RX.match(a.strip())
        if not m or a.strip()[0] in "+-" or re.match(r"^end([+\-]|$)", a.strip()):
            continue
        w0 = m.group("w").strip().split()[0].lower()
        if w0 in seen:
            continue
        seen.add(w0)
        occ = [round(t, 2) for (w, t, _) in words.w if w == w0]
        if len(occ) > 1:
            out.append(f"  '{w0}' x{len(occ)}: " + ", ".join(f"#{i + 1}={t}" for i, t in enumerate(occ)))
    return out
