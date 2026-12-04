"""Render a part from part.yaml + words.json.
  python3 render.py PART_DIR --sheet            contact sheet (one frame per shot) + out-of-frame warnings -> out/sheet.jpg
  python3 render.py PART_DIR --at 3.2 7.5       full-res stills -> out/still_XXX.jpg
  python3 render.py PART_DIR --preview          960x540 video (cached per shot) -> out/preview.mp4
  python3 render.py PART_DIR --final            1920x1080 video (cached per shot) -> out/video.mp4 (+ mux with out/mix.wav or voice)
  options: --jobs 2 (max 2: 4 ran out of memory), --only 3,4 (re-render these shots), --list (print shot times)
part.yaml:
  theme: {...}            see kit.THEME
  voice: voice.mp3        (in PART_DIR)
  duration: 41.1          optional (default: voice length)
  hits: [word, ...]       extra shake hits
  shots: - {type, at, tr, ...layers: [...]}   tr = cut|whip|flash|fade|dip|xfade|ink (transition INTO this shot)"""
import argparse, glob, hashlib, json, os, subprocess, sys
from multiprocessing import Pool
import numpy as np
import yaml
from PIL import Image, ImageDraw
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kit as K
import templates as T
import templates_b  # noqa: registers part B
import timeline as TL
from kit import prog, eo, clamp

P = {}   # loaded part (per process)


def load(part_dir, size=(1920, 1080)):
    part_dir = os.path.abspath(part_dir)
    spec = yaml.safe_load(open(os.path.join(part_dir, "part.yaml")))
    K.set_project(part_dir)
    if tuple(size) != (K.W, K.H):
        K.set_size(*size)
    K.set_theme(spec.get("theme", {}))
    words = TL.Words(os.path.join(part_dir, "words.json"))
    dur = spec.get("duration")
    if not dur:
        v = os.path.join(part_dir, spec.get("voice", "voice.mp3"))
        dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", v],
                                   capture_output=True, text=True).stdout.strip() or words.end() + 0.6) if os.path.exists(v) else words.end() + 0.6
    shots = spec["shots"]
    B = []
    for k, s in enumerate(shots):
        B.append(0.0 if k == 0 else TL.resolve(s["at"], words, lead=TL.LEAD_CUT))
    B.append(float(dur))
    for k in range(len(shots)):
        if B[k + 1] <= B[k] + 0.2:
            raise ValueError(f"shot {k} ({shots[k].get('at')}) is too short or out of order: {B[k]:.2f}-{B[k + 1]:.2f}")
    hits = [TL.resolve(h, words) for h in spec.get("hits", [])]
    P.update(dir=part_dir, spec=spec, words=words, shots=shots, B=B, dur=float(dur), hits=hits, size=tuple(size))
    return P


def R(a, sh):
    return TL.resolve(a, P["words"], sh)


def raw_shot(k, t):
    s, B = P["shots"][k], P["B"]
    cx = T.Ctx(B[k], B[k + 1], R)
    return T.draw_shot(s, t, cx), cx


def tr_of(k):
    return P["shots"][k].get("tr", "cut") if 0 <= k < len(P["shots"]) else None


def frame(k, t, i):
    B = P["B"]
    a, cx = raw_shot(k, t)
    flash = 0.0
    nxt, cur = tr_of(k + 1), tr_of(k)
    # outgoing side of the next transition
    if nxt == "whip":
        w = prog(t, B[k + 1] - 0.18, 0.18)
        if w > 0:
            a = K.motion_blur_x(np.roll(a, -int(700 * eo(w) * K.W / 1920), 1), 220 * w)
    elif nxt in ("fade", "dip"):
        w = prog(t, B[k + 1] - 0.3, 0.3)
        a = a * (1 - (0.85 if nxt == "fade" else 1.0) * w)
    # incoming side
    if cur == "whip":
        w = 1 - prog(t, B[k], 0.18)
        if w > 0:
            a = K.motion_blur_x(np.roll(a, int(600 * eo(w) * K.W / 1920), 1), 220 * w)
    elif cur == "flash":
        flash = K.flash_at(t, [B[k]], 0.25, 0.45)
    elif cur in ("fade", "dip"):
        a = a * (0.15 + 0.85 * eo(prog(t, B[k], 0.4)))
    elif cur in ("xfade", "ink") and k > 0:
        w = prog(t, B[k], 0.5)
        if w < 1:
            prev, _ = raw_shot(k - 1, t)
            if cur == "xfade":
                m = eo(w)
            else:   # ink bleed: noisy mask spreading from the centre
                m = ink_mask(w)
            a = prev * (1 - m) + a * m
    for bk, sh in ((B[k], k), (B[k + 1], k + 1)):
        if tr_of(sh) == "wipe":
            a = wipe_band(a, t, bk, P["shots"][sh].get("wipe_color", "accent"))
    hits = cx.hits + [h for h in P["hits"] if B[k] - 0.3 <= h < B[k + 1]]
    flash += K.flash_at(t, cx.flashes, 0.2, 0.35)
    return K.finish(a, i, K.shake_at(t, [h - 0.04 for h in hits]), min(0.8, flash))


def wipe_band(a, t, b, colr):
    """diagonal colour band sweeping across the cut at b (0.44 s)"""
    p = (t - (b - 0.22)) / 0.44
    if not 0 < p < 1:
        return a
    import cv2
    W_, H_ = a.shape[1], a.shape[0]
    sk = int(260 * W_ / 1920)
    if p < 0.5:
        xa, xb = -sk, -sk + (W_ + 2 * sk) * K.eio(p * 2)
    else:
        xa, xb = -sk + (W_ + 2 * sk) * K.eio((p - 0.5) * 2), W_ + sk
    m = np.zeros((H_, W_), np.float32)
    pts = np.array([[xa, 0], [xb, 0], [xb - sk, H_], [xa - sk, H_]], np.int32)
    cv2.fillConvexPoly(m, pts, 1.0, cv2.LINE_AA)
    c = np.array(K.col(colr), np.float32) / 255
    return a * (1 - m[..., None]) + c * m[..., None]


_INK = {}


def ink_mask(w):
    if "n" not in _INK or _INK["n"].shape[:2] != (K.H, K.W):
        rs = np.random.default_rng(5)
        import cv2
        n = cv2.resize(rs.random((K.H // 24, K.W // 24)).astype(np.float32), (K.W, K.H), interpolation=cv2.INTER_CUBIC)
        yy, xx = np.mgrid[0:K.H, 0:K.W].astype(np.float32)
        r = np.hypot((xx - K.W / 2) / K.W, (yy - K.H / 2) / K.H)
        _INK["n"] = (r / r.max() * 0.7 + n * 0.3)[..., None]
    return np.clip((eo(w) * 1.25 - _INK["n"]) / 0.12, 0, 1)


def scene(t, i):
    B = P["B"]
    k = next((j for j in range(len(B) - 1) if t < B[j + 1]), len(B) - 2)
    return frame(k, t, i)


# ------------------------------------------------------------------ caching per shot
def _imgs(o, out):
    if isinstance(o, dict):
        for kk, v in o.items():
            if kk in ("img", "fg", "logo", "desk") and v is not None and not isinstance(v, (dict, list)) and v != "desk":
                out.add(K.img_path(v))
            _imgs(v, out)
    elif isinstance(o, list):
        for v in o:
            _imgs(v, out)


def code_hash():
    h = hashlib.sha1()
    for f in ("kit.py", "templates.py", "templates_b.py", "render.py"):
        h.update(open(os.path.join(HERE, f), "rb").read())
    return h.hexdigest()[:10]


def shot_key(k, ch):
    B, shots = P["B"], P["shots"]
    deps = {"s": shots[k], "t": [round(B[k], 3), round(B[k + 1], 3)], "nx": tr_of(k + 1), "theme": P["spec"].get("theme"),
            "size": P["size"], "hits": [h for h in P["hits"] if B[k] - 0.3 <= h < B[k + 1]], "code": ch}
    if tr_of(k) in ("xfade", "ink") and k > 0:
        deps["prev"] = [shots[k - 1], round(B[k - 1], 3)]
    imgs = set()
    _imgs(deps, imgs)
    _imgs({"t": P["spec"].get("theme")}, imgs)
    deps["im"] = sorted((p, os.path.getmtime(p) if os.path.exists(p) else 0) for p in imgs)
    return hashlib.sha1(json.dumps(deps, sort_keys=True, default=str).encode()).hexdigest()[:16]


def _work(args):
    part_dir, size, k, path = args
    if not P or P.get("size") != tuple(size):
        load(part_dir, size)
    f0, f1 = round(P["B"][k] * K.FPS), round(P["B"][k + 1] * K.FPS)
    tmp = path + ".tmp.mp4"
    K.render_frames(tmp, scene, f0, f1, crf=16 if size[0] >= 1920 else 22)
    os.replace(tmp, path)
    return k


def render_video(part_dir, size, jobs=2, only=None, name="video"):
    load(part_dir, size)
    ch = code_hash()
    sd = os.path.join(K.OUT, "seg")
    os.makedirs(sd, exist_ok=True)
    segs, todo = [], []
    for k in range(len(P["shots"])):
        path = os.path.join(sd, f"{size[0]}_{k:03d}_{shot_key(k, ch)}.mp4")
        segs.append(path)
        if not os.path.exists(path) or (only and k in only):
            todo.append((P["dir"], size, k, path))
    print(f"shots {len(segs)}, rendering {len(todo)} (cached {len(segs) - len(todo)})", flush=True)
    if todo:
        with Pool(min(jobs, len(todo))) as pool:
            for k in pool.imap_unordered(_work, todo):
                print(f"  shot {k} done", flush=True)
    lst = os.path.join(K.OUT, f"{name}_list.txt")
    open(lst, "w").write("".join(f"file '{p}'\n" for p in segs))
    out = os.path.join(K.OUT, f"{name}.mp4")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", out], check=True)
    # remove stale segments of this size
    keep = set(segs)
    for f in glob.glob(os.path.join(sd, f"{size[0]}_*.mp4")):
        if f not in keep:
            os.remove(f)
    return out


def mux(part_dir, video, out_name):
    aud = os.path.join(K.OUT, "mix.wav")
    if not os.path.exists(aud):
        aud = os.path.join(part_dir, P["spec"].get("voice", "voice.mp3"))
    out = os.path.join(K.OUT, out_name)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", video, "-i", aud, "-map", "0:v", "-map", "1:a", "-c:v", "copy",
                    "-c:a", "aac", "-b:a", "192k", "-t", f"{P['dur']:.3f}", "-movflags", "+faststart", out], check=True)
    return out


# ------------------------------------------------------------------ QA: contact sheet + out-of-frame check
def sheet(part_dir):
    load(part_dir, (960, 540))
    tiles, warn = [], []
    B = P["B"]
    for k, s in enumerate(P["shots"]):
        t = B[k] + 0.8 * (B[k + 1] - B[k])
        K.TRACK = []
        f = scene(t, int(t * K.FPS))
        for (x0, y0, x1, y1) in K.TRACK:
            if x0 < -2 or y0 < -2 or x1 > 1922 or y1 > 1082:
                warn.append(f"shot {k} ({s.get('type', 'photo')}) t={t:.1f}: element out of frame "
                            f"[{x0:.0f},{y0:.0f} - {x1:.0f},{y1:.0f}]")
        K.TRACK = None
        im = Image.fromarray(f).resize((480, 270))
        d = ImageDraw.Draw(im)
        lab = f"#{k} {B[k]:.1f}s {s.get('type', 'photo')}"
        d.rectangle([0, 0, 8 + 8 * len(lab), 22], fill=(0, 0, 0))
        d.text((5, 4), lab, fill=(255, 255, 255))
        tiles.append(im)
    cols = 4
    sh = Image.new("RGB", (480 * cols, 270 * ((len(tiles) + cols - 1) // cols)), (20, 20, 20))
    for i, im in enumerate(tiles):
        sh.paste(im, ((i % cols) * 480, (i // cols) * 270))
    p = os.path.join(K.OUT, "sheet.jpg")
    sh.save(p, quality=82)
    print(p)
    for w in warn:
        print("WARN", w)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part")
    ap.add_argument("--sheet", action="store_true")
    ap.add_argument("--at", nargs="*", type=float)
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    only = [int(x) for x in a.only.split(",") if x.strip()] or None
    if a.list:
        load(a.part)
        anchors = [s.get("at") for s in P["shots"]] + [L.get("at") for s in P["shots"] for L in s.get("layers", [])]
        for k, s in enumerate(P["shots"]):
            print(f"#{k:2d} {P['B'][k]:6.2f}-{P['B'][k + 1]:6.2f}  {s.get('type', 'photo'):8s} tr={s.get('tr', 'cut')}")
        for line in TL.check_repeats(P["words"], anchors):
            print(line)
    if a.sheet:
        sheet(a.part)
    if a.at:
        load(a.part)
        for t in a.at:
            p = os.path.join(K.OUT, f"still_{t:06.2f}.jpg")
            Image.fromarray(scene(t, int(t * K.FPS))).save(p, quality=88)
            print(p)
    if a.preview:
        v = render_video(a.part, (960, 540), a.jobs, only, "preview_video")
        print(mux(a.part, v, "preview.mp4"))
    if a.final:
        v = render_video(a.part, (1920, 1080), a.jobs, only, "video")
        print(mux(a.part, v, "final.mp4"))


if __name__ == "__main__":
    main()
