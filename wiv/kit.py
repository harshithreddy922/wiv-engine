"""Worth It with Harshith - visual kit.  Theme-driven: every video sets its own palette, fonts and film grade
(set_theme(dict) from part.yaml `theme:`), so no look is hard-coded.  Layout units are always 1920x1080.
Call set_project(dir) first: images in <dir>/img/NN.png (or <video>/img shared by parts), output in <dir>/out."""
import math, os, subprocess, urllib.request
from functools import lru_cache
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont, ImageFilter

W, H, FPS = 1920, 1080, 30
HERE = os.path.dirname(os.path.abspath(__file__))
FD = os.path.join(HERE, "fonts")
PROJ = os.getcwd()
IMG = os.path.join(PROJ, "img")
OUT = os.path.join(PROJ, "out")


def set_project(d):
    global PROJ, IMG, OUT
    PROJ = os.path.abspath(d)
    own = os.path.join(PROJ, "img")
    up = os.path.join(os.path.dirname(PROJ), "img")
    IMG = own if os.path.isdir(own) or not os.path.isdir(up) else up
    OUT = os.path.join(PROJ, "out")
    os.makedirs(OUT, exist_ok=True)


def set_size(w, h):
    """960x540 for fast previews"""
    global W, H
    W, H = w, h
    for f in (grain_arr, vig_arr, desk_arr, photo, rgba):
        f.cache_clear()


# ------------------------------------------------------------------ colours
RED = (224, 64, 47)
WHITE = (246, 244, 238)
CREAM = (240, 230, 208)
YEL = (255, 214, 64)
HILITE = (255, 226, 60)
GREEN = (120, 214, 130)
GREY = (170, 170, 168)
COLORS = dict(red=RED, white=WHITE, cream=CREAM, yellow=YEL, hilite=HILITE, green=GREEN, grey=GREY, black=(0, 0, 0),
              amber=(255, 170, 60), teal=(111, 176, 190), cyan=(110, 220, 255), ember=(255, 110, 50))

# theme defaults (a neutral cool look); part.yaml `theme:` overrides any key
THEME = dict(
    accent="#6EDCFF", accent2="#FFD640", text="#F0E6D0", loss="#E0402F", band=0.65,
    font_caption="cinzel", font_small="cormorant", font_label="osw", font_number="anton", font_punch="cinzel",
    grade=dict(contrast=0.18, sat=0.88, shadows=[0.00, 0.02, 0.05], highs=[0.03, 0.01, -0.02], lift=0.02),
    vignette=0.75, grain=0.03, desk=None,
)
EXTRA_FONTS = {"cinzel": ("Cinzel.ttf", "ofl/cinzel/Cinzel%5Bwght%5D.ttf"),
               "cormorant": ("Cormorant.ttf", "ofl/cormorantgaramond/CormorantGaramond%5Bwght%5D.ttf")}


def col(c, default=WHITE):
    if c is None:
        return default
    if isinstance(c, str):
        if c.startswith("#"):
            return tuple(int(c[i:i + 2], 16) for i in (1, 3, 5))
        if c in ("accent", "accent2", "text", "loss") or (isinstance(THEME.get(c), str) and THEME[c].startswith("#")):
            return col(THEME[c])
        return COLORS[c]
    return tuple(int(v) for v in c)


def set_theme(t):
    """t: dict from part.yaml.  fonts: {key: 'ofl/xxx/File.ttf'} registers extra Google Fonts"""
    for k, v in (t or {}).items():
        if k == "fonts":
            for key, gp in v.items():
                EXTRA_FONTS[key] = (os.path.basename(gp).replace("%5B", "[").replace("%5D", "]"), gp)
        elif k == "grade" and isinstance(v, dict):
            THEME["grade"] = {**THEME["grade"], **v}
        else:
            THEME[k] = v
    for f in (photo, desk_arr, font, _cmap, text):
        f.cache_clear()


FONTS = {
    "anton": "Anton.ttf", "bebas": "Bebas.ttf", "inter": "Inter.ttf", "play": "Playfair.ttf", "osw": "Oswald.ttf",
    "courier": "CourierPrime-Bold.ttf", "elite": "SpecialElite.ttf", "barlow": "Barlow-Black.ttf",
    "barlow_semi": "Barlow-SemiBold.ttf",
}


def _font_file(name):
    if name in FONTS:
        return os.path.join(FD, FONTS[name])
    fn, gp = EXTRA_FONTS[name]
    p = os.path.join(FD, fn)
    if not os.path.exists(p):
        os.makedirs(FD, exist_ok=True)
        urllib.request.urlretrieve("https://raw.githubusercontent.com/google/fonts/main/" + gp, p)
    return p


def fname(role):
    """'caption' -> theme font key; plain keys pass through"""
    return THEME.get("font_" + role, role)


@lru_cache(None)
def font(name, size, weight=None):
    f = ImageFont.truetype(_font_file(fname(name)), size)
    if weight:
        try:
            f.set_variation_by_axes([weight])
        except Exception:
            pass
    return f


@lru_cache(None)
def _cmap(name):
    from fontTools.ttLib import TTFont
    return set(TTFont(_font_file(fname(name))).getBestCmap())


# ------------------------------------------------------------------ easing
def clamp(x, a=0.0, b=1.0):
    return max(a, min(b, x))


def prog(t, t0, d):
    return clamp((t - t0) / d) if d > 0 else float(t >= t0)


def eo(x):
    return 1 - (1 - x) ** 3


def eo5(x):
    return 1 - (1 - x) ** 5


def eio(x):
    return 4 * x ** 3 if x < 0.5 else 1 - (-2 * x + 2) ** 3 / 2


def lerp(a, b, x):
    return a + (b - a) * x


def spring(t, t0, k=9.0, w=18.0):
    if t < t0:
        return 0.0
    p = t - t0
    return 1 - math.exp(-k * p) * math.cos(w * p)


# ------------------------------------------------------------------ images + the one film grade
def film(a, g=None):
    """the video's single film grade: S-curve, split tone, saturation"""
    g = g or THEME["grade"]
    a = np.clip(a, 0, 1)
    c = g.get("contrast", 0.15)
    a = a + (0.5 - 0.5 * np.cos(math.pi * a) - a) * min(1.0, 2 * c)   # gentle S-curve
    l = a.mean(2, keepdims=True)
    a = l + (a - l) * g.get("sat", 0.9)
    a = a + np.array(g.get("shadows", [0, 0, 0]), np.float32) * (1 - l) ** 2 + np.array(g.get("highs", [0, 0, 0]), np.float32) * l ** 2
    a = g.get("lift", 0.0) + a * (1 - g.get("lift", 0.0))
    return np.clip(a, 0, 1).astype(np.float32)


def grade(a, kind):
    if kind in ("film", True):
        return film(a)
    if kind == "dark":
        return (film(a) * 0.5).astype(np.float32)
    if kind == "mono":
        f = film(a)
        return (f.mean(2, keepdims=True) * 0.8 + f * 0.2).astype(np.float32)
    if kind == "none" or not kind:
        return a
    return film(a)


def img_path(n):
    if isinstance(n, int) or (isinstance(n, str) and n.isdigit()):
        return os.path.join(IMG, f"{int(n):02d}.png")
    return os.path.join(IMG, n if os.path.splitext(n)[1] else n + ".png")


@lru_cache(None)
def photo(n, kind="film", maxw=3000):
    p = img_path(n)
    im = cv2.imread(p, cv2.IMREAD_COLOR)
    if im is None:
        raise FileNotFoundError(p)
    im = im[:, :, ::-1]
    h, w = im.shape[:2]
    mw = int(maxw * W / 1920)
    if w > mw:
        im = cv2.resize(im, (mw, int(h * mw / w)), interpolation=cv2.INTER_AREA)
    return grade(im.astype(np.float32) / 255, kind)


@lru_cache(None)
def rgba(n, maxw=2400):
    im = cv2.imread(img_path(n), cv2.IMREAD_UNCHANGED)
    if im is None:
        raise FileNotFoundError(img_path(n))
    if im.ndim == 2:
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    if im.shape[2] == 3:
        im = np.dstack([im, np.full(im.shape[:2], 255, np.uint8)])
    im = im[:, :, [2, 1, 0, 3]]
    h, w = im.shape[:2]
    if w > maxw:
        im = cv2.resize(im, (maxw, int(h * maxw / w)), interpolation=cv2.INTER_AREA)
    a = im.astype(np.float32) / 255
    a[..., :3] = film(a[..., :3])
    return a


def cover(a, t_zoom=1.0, cx=0.5, cy=0.5, w=None, h=None, rot=0.0):
    w = w or W
    h = h or H
    ih, iw = a.shape[:2]
    s = max(w / iw, h / ih) * t_zoom
    fw, fh = w / (s * iw), h / (s * ih)
    cx = min(max(cx, fw / 2), 1 - fw / 2) if fw < 1 else 0.5
    cy = min(max(cy, fh / 2), 1 - fh / 2) if fh < 1 else 0.5
    M = np.array([[s, 0, w / 2 - s * cx * iw], [0, s, h / 2 - s * cy * ih]], np.float32)
    if rot:
        R = cv2.getRotationMatrix2D((w / 2, h / 2), rot, 1.0)
        M = (np.vstack([R, [0, 0, 1]]) @ np.vstack([M, [0, 0, 1]]))[:2].astype(np.float32)
    return cv2.warpAffine(a, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def img_to_screen(a_shape, z, cx, cy, u, v):
    """image-fraction point (u,v) -> layout px for cover(a, z, cx, cy).  Use to draw graphics ON the real image."""
    ih, iw = a_shape[:2]
    s = max(1920 / iw, 1080 / ih) * z
    fw, fh = 1920 / (s * iw), 1080 / (s * ih)
    cx = min(max(cx, fw / 2), 1 - fw / 2) if fw < 1 else 0.5
    cy = min(max(cy, fh / 2), 1 - fh / 2) if fh < 1 else 0.5
    return 960 + s * (u - cx) * iw, 540 + s * (v - cy) * ih


def blur(a, r):
    if r <= 0.3:
        return a
    return cv2.GaussianBlur(a, (0, 0), r * W / 1920)


def to_img(a):
    return Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)).convert("RGBA")


def to_arr(img):
    return np.asarray(img.convert("RGB")).astype(np.float32) / 255


# ------------------------------------------------------------------ text (per-glyph fallback to Inter, e.g. ₹)
def _runs(s, fnt):
    cm = _cmap(fnt)
    out = []
    for ch in s:
        f = fnt if (ord(ch) in cm or ch == " ") else "inter"
        if out and out[-1][1] == f:
            out[-1] = (out[-1][0] + ch, f)
        else:
            out.append((ch, f))
    return out


@lru_cache(None)
def text(s, fnt, size, color=WHITE, stroke=0, stroke_color=(0, 0, 0), track=0, weight=None):
    color = tuple(color)
    runs = _runs(s, fnt)
    f0 = font(fnt, size, weight)
    asc, desc = f0.getmetrics()
    pad = 20 + stroke
    chars = []
    for seg, fn in runs:
        f = font(fn, size, weight if fn == fnt else None)
        for c in seg:
            chars.append((c, f, f.getlength(c) + track))
    tw = int(sum(c[2] for c in chars) - (track if chars else 0)) + 4
    im = Image.new("RGBA", (max(1, tw + 2 * pad), asc + desc + 2 * pad), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    if not track and len(runs) == 1:
        d.text((pad, pad), s, font=f0, fill=color, stroke_width=stroke, stroke_fill=stroke_color)
    else:
        x = pad
        for c, f, wd in chars:
            fa = f.getmetrics()[0]
            d.text((x, pad + asc - fa), c, font=f, fill=color, stroke_width=stroke, stroke_fill=stroke_color)
            x += wd
    bb = im.getbbox()
    if bb is None:
        return im
    return im.crop((max(0, bb[0] - 20), max(0, bb[1] - 20), min(im.width, bb[2] + 20), min(im.height, bb[3] + 20)))


def wrap_lines(s, fnt, size, maxw, track=0):
    words, lines, cur = s.split(), [], ""
    for w_ in words:
        trial = (cur + " " + w_).strip()
        if cur and text(trial, fnt, size, track=track).width - 40 > maxw:
            lines.append(cur)
            cur = w_
        else:
            cur = trial
    if cur:
        lines.append(cur)
    return lines


@lru_cache(None)
def text_block(s, fnt, size, color=WHITE, maxw=1500, track=0, lh=1.12, align="c"):
    lines = wrap_lines(s, fnt, size, maxw, track)
    sprs = [text(l, fnt, size, color, track=track) for l in lines]
    step = int(size * lh)
    w = max(sp.width for sp in sprs)
    h = step * (len(sprs) - 1) + sprs[-1].height
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    for k, sp in enumerate(sprs):
        x = (w - sp.width) // 2 if align == "c" else 0
        im.alpha_composite(sp, (x, k * step))
    return im


def shadow(spr, blur_r=18, off=(0, 14), opacity=0.6):
    pad = blur_r * 3 + max(abs(off[0]), abs(off[1]))
    big_ = Image.new("RGBA", (spr.width + 2 * pad, spr.height + 2 * pad), (0, 0, 0, 0))
    am = Image.new("L", big_.size, 0)
    am.paste(spr.getchannel("A"), (pad + off[0], pad + off[1]))
    sh = Image.new("RGBA", big_.size, (0, 0, 0, 0))
    sh.putalpha(am.filter(ImageFilter.GaussianBlur(blur_r)).point(lambda v: int(v * opacity)))
    big_.alpha_composite(sh)
    big_.alpha_composite(spr, (pad, pad))
    return big_


def glow(spr, radius=24, color=(0, 0, 0), strength=1.2):
    pad = radius * 3
    big_ = Image.new("RGBA", (spr.width + 2 * pad, spr.height + 2 * pad), (0, 0, 0, 0))
    g = Image.new("RGBA", big_.size, tuple(color) + (0,))
    am = Image.new("L", big_.size, 0)
    am.paste(spr.getchannel("A"), (pad, pad))
    g.putalpha(am.filter(ImageFilter.GaussianBlur(radius)).point(lambda v: int(min(255, v * strength))))
    big_.alpha_composite(g)
    big_.alpha_composite(spr, (pad, pad))
    return big_


TRACK = None   # list -> records placed sprite boxes (layout units) for out-of-frame QA


def put(img, spr, cx, cy, scale=1.0, alpha=1.0, rot=0.0, anchor="c"):
    """place a sprite; coordinates/scale in 1920x1080 layout units"""
    k = W / 1920
    cx, cy, scale = cx * k, cy * k, scale * k
    if alpha <= 0.01 or scale <= 0.005:
        return
    if rot:
        spr = spr.rotate(rot, resample=Image.BICUBIC, expand=True)
    if abs(scale - 1) > 1e-3:
        spr = spr.resize((max(1, int(spr.width * scale)), max(1, int(spr.height * scale))), Image.BILINEAR)
    if alpha < 0.999:
        spr = spr.copy()
        spr.putalpha(spr.getchannel("A").point(lambda v: int(v * alpha)))
    x, y = {"c": (cx - spr.width / 2, cy - spr.height / 2), "l": (cx, cy - spr.height / 2),
            "r": (cx - spr.width, cy - spr.height / 2), "tl": (cx, cy)}.get(anchor, (cx - spr.width / 2, cy - spr.height))
    if TRACK is not None:
        TRACK.append((x / k, y / k, (x + spr.width) / k, (y + spr.height) / k))
    img.paste(spr, (int(round(x)), int(round(y))), spr)


def reveal_lr(spr, p):
    if p >= 1:
        return spr
    s = spr.copy()
    a = np.asarray(s.getchannel("A")).astype(np.float32)
    xx = np.arange(a.shape[1])[None, :]
    s.putalpha(Image.fromarray((a * np.clip((p * (a.shape[1] + 40) - xx) / 40, 0, 1)).astype(np.uint8)))
    return s


# ------------------------------------------------------------------ desk + paper in 3D
@lru_cache(None)
def _wood():
    rs = np.random.default_rng(7)
    h, w = 1200, 2100
    yy = np.linspace(0, 1, h)[:, None]
    xx = np.linspace(0, 1, w)[None, :]
    n = cv2.resize(rs.normal(0, 1, (60, 8)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    rings = np.sin((yy * 38 + n * 1.6 + 0.4 * np.sin(xx * 6)) * math.pi)
    fine = cv2.resize(rs.normal(0, 1, (400, 30)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    v = 0.5 + 0.18 * rings + 0.08 * fine
    a = np.array([0.16, 0.095, 0.055], np.float32)[None, None, :] * (0.55 + 0.6 * v[..., None])
    g = np.exp(-(((xx - 0.5) / 0.55) ** 2 + ((yy - 0.45) / 0.6) ** 2))[..., None]
    return np.clip(a * (0.8 + 1.1 * g), 0, 1).astype(np.float32)


@lru_cache(None)
def desk_arr():
    if THEME.get("desk") is not None:
        return np.clip(cover(photo(THEME["desk"]), 1.0) * 1.05, 0, 1).astype(np.float32)
    return cover(film(_wood()), 1.0)


@lru_cache(None)
def page_arr(n, maxw=2400):
    im = cv2.imread(img_path(n), cv2.IMREAD_UNCHANGED)
    if im is None:
        raise FileNotFoundError(img_path(n))
    if im.ndim == 2:
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    if im.shape[2] == 3:
        im = np.dstack([im, np.full(im.shape[:2], 255, np.uint8)])
    im = im[:, :, [2, 1, 0, 3]]
    h, w = im.shape[:2]
    if w > maxw:
        im = cv2.resize(im, (maxw, int(h * maxw / w)), interpolation=cv2.INTER_AREA)
    a = im.astype(np.float32) / 255
    rgb = a[..., :3] * np.array([0.97, 0.95, 0.9], np.float32)
    n_ = np.random.default_rng(3).normal(0, 0.012, a.shape[:2]).astype(np.float32)[..., None]
    return np.dstack([np.clip(rgb + n_, 0, 1), a[..., 3]]).astype(np.float32)


def highlight(page, boxes, ps, color=HILITE):
    """boxes in page fractions (x0,y0,x1,y1); ps = sweep progress per box"""
    if not boxes:
        return page
    a = page.copy()
    h, w = a.shape[:2]
    hcol = np.array(color, np.float32) / 255
    for (x0, y0, x1, y1), p in zip(boxes, ps):
        if p <= 0:
            continue
        X0, Y0, X1, Y1 = int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)
        sub = a[Y0:Y1, X0:int(lerp(X0, X1, p))]
        if sub.size == 0:
            continue
        rs = np.random.default_rng(int(X0 + Y0))
        hh = sub.shape[0]
        top = (rs.random(sub.shape[1]) * 0.12 * hh).astype(int)
        bot = hh - (rs.random(sub.shape[1]) * 0.10 * hh).astype(int)
        rows = np.arange(hh)[:, None]
        m = ((rows >= top[None, :]) & (rows < bot[None, :])).astype(np.float32)
        m = cv2.GaussianBlur(m, (5, 5), 1.5)[..., None] * 0.88
        sub[..., :3] = sub[..., :3] * (1 - m) + sub[..., :3] * hcol * m
    return a


def warp_on(bg, page, quad, shadow_=0.55):
    k = W / 1920
    h, w = page.shape[:2]
    M = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), np.float32(quad) * k)
    warped = cv2.warpPerspective(page, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    a = warped[..., 3:4]
    if shadow_ > 0:
        sh = cv2.warpPerspective(np.ones((h, w), np.float32), M, (W, H))
        sh = np.roll(np.roll(sh, int(26 * k), 0), int(14 * k), 1)
        bg = bg * (1 - cv2.GaussianBlur(sh, (0, 0), 28 * k)[..., None] * shadow_)
    return bg * (1 - a) + warped[..., :3] * a


def quad_from(cx, cy, w, h, rot_deg=0, tilt=0.0, persp=0.0):
    pts = np.array([[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]], np.float32)
    pts[0, 0] *= 1 - tilt
    pts[1, 0] *= 1 - tilt
    pts[0, 1] *= 1 - persp
    pts[1, 1] *= 1 - persp
    r = math.radians(rot_deg)
    R = np.array([[math.cos(r), -math.sin(r)], [math.sin(r), math.cos(r)]], np.float32)
    return (pts @ R.T) + np.array([cx, cy], np.float32)


# ------------------------------------------------------------------ finishing
@lru_cache(None)
def grain_arr(i):
    g = np.random.default_rng(900 + i).normal(0, 1, (H // 2, W // 2)).astype(np.float32)
    return cv2.resize(g, (W, H), interpolation=cv2.INTER_LINEAR)[..., None]


@lru_cache(None)
def vig_arr(strength):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    r = np.hypot((xx - W / 2) / (W * 0.6), (yy - H / 2) / (H * 0.6))
    return (1 - np.clip(r - 0.45, 0, 1) ** 1.6 * strength)[..., None].astype(np.float32)


def bloom(a, thr=0.72, amt=0.35, r=22):
    hi = np.clip(a - thr, 0, 1) / (1 - thr)
    return np.clip(a + cv2.GaussianBlur(hi, (0, 0), r * W / 1920) * amt, 0, 1)


def finish(a, i, shake=(0, 0), flash=0.0, flash_col=(1, 0.97, 0.9), fade=1.0):
    k = W / 1920
    if shake != (0, 0):
        M = np.float32([[1, 0, shake[0] * k], [0, 1, shake[1] * k]])
        a = cv2.warpAffine(a, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    a = a * vig_arr(THEME["vignette"]) + grain_arr(i % 10) * THEME["grain"]
    if flash > 0:
        a = a * (1 - flash) + np.array(flash_col, np.float32) * flash
    return (np.clip(a * fade, 0, 1) * 255).astype(np.uint8)


def shake_at(t, hits, amp=10, dur=0.26):
    for h in hits:
        p = t - h
        if 0 <= p < dur:
            k = amp * (1 - p / dur) ** 2
            return (k * math.sin(p * 97), k * math.cos(p * 71))
    return (0, 0)


def flash_at(t, hits, dur=0.15, amt=0.5):
    for h in hits:
        p = t - h
        if 0 <= p < dur:
            return amt * (1 - p / dur) ** 2
    return 0.0


def motion_blur_x(a, px):
    px = int(abs(px) * W / 1920)
    if px < 2:
        return a
    return cv2.filter2D(a, -1, np.full((1, px), 1 / px, np.float32))


# ------------------------------------------------------------------ bands, boxes, stamps
def band(img, y0, y1, a=None, x0=0, x1=1920):
    """feathered black shadow band (behind captions)"""
    a = int(255 * (THEME["band"] if a is None else a))
    k = W / 1920
    X0, X1, Y0, Y1 = int(x0 * k), int(x1 * k), int(y0 * k), int(y1 * k)
    w, h = max(1, X1 - X0), max(1, Y1 - Y0)
    gy = np.linspace(0, 1, h)
    gy = np.minimum(gy / 0.35, 1) * np.minimum((1 - gy) / 0.35, 1)
    gx = np.linspace(0, 1, w)
    gx = np.minimum(gx / 0.18, 1) * np.minimum((1 - gx) / 0.18, 1) if x1 - x0 < 1900 else np.ones(w)
    m = (np.clip(gy, 0, 1)[:, None] * np.clip(gx, 0, 1)[None, :]) ** 1.3 * a
    s = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    s.putalpha(Image.fromarray(m.astype(np.uint8)))
    img.alpha_composite(s, (max(0, X0), max(0, Y0)))


@lru_cache(None)
def box(s, fnt="label", size=48, fg=WHITE, padx=28, pady=12, a=175, track=4, bar=None):
    tx = text(s, fnt, size, fg, track=track)
    w, h = tx.width - 40 + 2 * padx + (10 if bar else 0), tx.height - 40 + 2 * pady
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([0, 0, w - 1, h - 1], 10, fill=(0, 0, 0, a))
    if bar:
        d.rectangle([0, 6, 7, h - 7], fill=tuple(bar) + (255,))
    im.alpha_composite(tx, (padx - 20 + (10 if bar else 0), pady - 20))
    return im


@lru_cache(None)
def stamp(s1, s2="", color=RED, size=150):
    a = text(s1, "number", size, color, track=10)
    w, h = a.width + 50, a.height + (70 if s2 else 20)
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([6, 6, w - 7, h - 7], 24, outline=tuple(color) + (255,), width=14)
    d.rounded_rectangle([28, 28, w - 29, h - 29], 16, outline=tuple(color) + (200,), width=4)
    im.alpha_composite(a, (w // 2 - a.width // 2, 10))
    if s2:
        b = text(s2, "label", 40, color, track=8)
        im.alpha_composite(b, (w // 2 - b.width // 2, h - 95))
    arr = np.asarray(im).astype(np.float32)
    arr[..., 3] *= (np.random.default_rng(9).random(arr.shape[:2]) > 0.12) * 0.94
    return Image.fromarray(arr.astype(np.uint8))


def roll(t, t0, t1, v0, v1, decimals=0):
    x = eo(clamp((t - t0) / (t1 - t0))) if t1 > t0 else 1
    v = lerp(v0, v1, x)
    return round(v, decimals) if decimals else int(round(v))


def inr(v, decimals=0):
    """Indian grouping: 1234567 -> 12,34,567 (keeps decimals)"""
    neg = v < 0
    whole = int(abs(v))
    s = str(whole)
    if len(s) > 3:
        head, tail = s[:-3], s[-3:]
        parts = []
        while len(head) > 2:
            parts.insert(0, head[-2:])
            head = head[:-2]
        if head:
            parts.insert(0, head)
        s = ",".join(parts) + "," + tail
    if decimals:
        s += f"{abs(v) - whole:.{decimals}f}"[1:]
    return ("-" if neg else "") + s


@lru_cache(None)
def card(n, w=520, h=340, label="", tag="", border=None):
    pic = cover(photo(n), 1.0, 0.5, 0.5, w, h)
    border = border or col("accent")
    W2 = w + 40
    top = 60 if tag else 20
    H2 = top + h + (110 if label else 20)
    im = Image.new("RGBA", (W2, H2), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([0, 0, W2 - 1, H2 - 1], 22, fill=(14, 14, 16, 235), outline=tuple(border) + (210,), width=3)
    if tag:
        a = text(tag, "label", 34, border, track=10)
        im.alpha_composite(a, (W2 // 2 - a.width // 2, -4))
    p = to_img(pic)
    m = Image.new("L", p.size, 0)
    ImageDraw.Draw(m).rounded_rectangle([0, 0, p.width - 1, p.height - 1], 14, fill=255)
    p.putalpha(m)
    im.alpha_composite(p, (20, top))
    if label:
        b = text_block(label, "caption", 46, col("text"), W2 - 40, 2)
        if b.width > W2 - 20:
            b = b.resize((W2 - 20, int(b.height * (W2 - 20) / b.width)))
        im.alpha_composite(b, (W2 // 2 - b.width // 2, top + h + 4))
    return shadow(im, 18, (0, 14), 0.6)


def render_frames(path, frame_fn, f0, f1, crf=16):
    proc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                             "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
                             "-pix_fmt", "yuv420p", path], stdin=subprocess.PIPE)
    for i in range(f0, f1):
        proc.stdin.write(frame_fn(i / FPS, i).tobytes())
    proc.stdin.close()
    proc.wait()
    return path
