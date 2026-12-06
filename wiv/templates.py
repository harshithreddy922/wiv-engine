"""Shot templates + overlay layers.  Each shot type: fn(spec, t, cx) -> float RGB array (layout drawn at W x H).
cx = Ctx: cx.t0, cx.t1 (shot bounds), cx.R(anchor) -> seconds.  Layers are drawn after the shot by draw_layers().
All coordinates are 1920x1080 layout units; image points can be given as image fractions via kit.img_to_screen."""
import math
from functools import lru_cache
import numpy as np
from PIL import Image, ImageDraw
import kit as K
from kit import prog, eo, eo5, eio, lerp, clamp, spring, col


class Ctx:
    def __init__(self, t0, t1, resolver):
        self.t0, self.t1, self._r = t0, t1, resolver
        self.hits, self.flashes = [], []      # filled by layers (shake / flash times)
        self.view = None                      # (img shape, z, cx, cy) of the current photo, for on-image graphics

    def R(self, a, default=None):
        if a is None:
            return default
        return self._r(a, (self.t0, self.t1))

    def e(self, t, d=None):
        """eased 0..1 progress through the shot"""
        return eio(clamp((t - self.t0) / max(0.1, (d or (self.t1 - self.t0)))))


def _pair(v, d):
    return (v, v) if isinstance(v, (int, float)) else tuple(v) if v else d


# ================================================================== SHOT TYPES
def shot_photo(s, t, cx):
    """full-frame photo with slow push/pan.  img, zoom [a,b], focus [[x,y],[x,y]] (image fractions), grade, dim,
    bloom, desat (bool or anchor: red-slash 'out' look)"""
    a = K.photo(s["img"], s.get("grade", "film"))
    z = _pair(s.get("zoom"), (1.0, 1.12))
    f = s.get("focus") or [[0.5, 0.5], [0.5, 0.5]]
    if isinstance(f[0], (int, float)):
        f = [f, f]
    e = cx.e(t)
    Z, X, Y = lerp(*z, e), lerp(f[0][0], f[1][0], e), lerp(f[0][1], f[1][1], e)
    cx.view = (a.shape, Z, X, Y)
    out = K.cover(a, Z, X, Y) * s.get("dim", 1.0)
    if s.get("desat"):
        p = eo(prog(t, cx.R(s["desat"], cx.t0) if s["desat"] is not True else cx.t0, 0.4))
        g = out.mean(2, keepdims=True)
        out = lerp(out, g * 0.8, p)
    return K.bloom(out, 0.78, s.get("bloom", 0.22), 18)


def shot_doc(s, t, cx):
    """real document/page sliding onto the desk, highlighter sweeps.  img; hl: [[x0,y0,x1,y1, at, dur?], ...] page
    fractions; side: right|left|bottom; rot; width (px); focus [x,y] (layout fraction to push into); zoom [a,b]"""
    if s.get("style") in ("guilloche", "frosted", "market", "mesh", "marble"):
        import templates_c as C   # board backdrop as the desk
        desk = C._style_bg(s["style"], K.W, K.H, s.get("bg_img"))
    else:
        desk = K.blur(K.desk_arr(), s.get("desk_blur", 0.0)) * s.get("desk_dim", 1.0)
    pin = eo5(prog(t, cx.t0 - 0.1, 0.5))
    page0 = K.page_arr(s["img"])
    pw = s.get("width", 1250)
    ph = pw * page0.shape[0] / page0.shape[1]
    if ph > 900:
        pw, ph = pw * 900 / ph, 900
    hl = s.get("hl", [])
    boxes = [tuple(h[:4]) for h in hl]
    ps = [eio(prog(t, cx.R(h[4]), h[5] if len(h) > 5 else 0.5)) for h in hl]
    page = K.highlight(page0, boxes, ps, col(s.get("hl_color", "hilite")))
    side = s.get("side", "right")
    dx, dy = {"right": (1500, 0), "left": (-1500, 0), "bottom": (0, 1100)}[side]
    rot = s.get("rot", -2.0)
    q = K.quad_from(960 + dx * (1 - pin), 520 + dy * (1 - pin) + 60 * (1 - pin), pw, ph,
                    lerp(rot - 10 * (1 if dx >= 0 else -1), rot, pin), tilt=0.02)
    out = K.warp_on(desk, page, q, 0.6)
    z = _pair(s.get("zoom"), (1.0, 1.05))
    fx, fy = s.get("focus", [0.5, 0.5])
    return K.cover(out, lerp(*z, cx.e(t)), fx, fy)


def shot_cards(s, t, cx):
    """1-3 photo cards dealt onto a blurred background.  items: [{img, label, tag, at}], bg (img or 'desk'),
    stamp: {text, at, on: index|null, color}"""
    bgk = s.get("bg", "desk")
    bg = K.desk_arr() if bgk == "desk" else K.cover(K.photo(bgk), 1.05)
    img = K.to_img(K.blur(bg, 6) * 0.45)
    items = s["items"]
    n = len(items)
    xs = {1: [960], 2: [560, 1360], 3: [380, 960, 1540]}[n]
    w = {1: 760, 2: 640, 3: 500}[n]
    stp = s.get("stamp")
    t_st = cx.R(stp["at"]) if stp else None
    for k, it in enumerate(items):
        ta = cx.R(it.get("at"), cx.t0 + 0.3 * k)
        p = eo5(prog(t, ta, 0.4))
        if p <= 0:
            continue
        dim = 1.0
        if stp is not None and t_st is not None and t >= t_st and stp.get("on") not in (None, k):
            dim = 0.55
        spr = K.card(it["img"], w, int(w * 0.62), it.get("label", ""), it.get("tag", ""))
        K.put(img, spr, xs[k] + (1 - p) * 320, 520 + (1 - p) * 40, 1.0, p * dim, rot=lerp(8, (-2, 1, -1)[k % 3], p))
    return K.cover(K.to_arr(img), lerp(1.0, 1.04, cx.e(t)), 0.5, 0.5)


def shot_counter(s, t, cx):
    """big rolling number over a dimmed photo.  img (bg), value [from,to] or to, at, until, prefix, suffix,
    decimals, color, label (small line above), grouping: indian|plain"""
    bg = K.photo(s["img"]) if s.get("img") is not None else K.desk_arr()
    a = K.blur(K.cover(bg, lerp(1.05, 1.15, cx.e(t))), s.get("blur", 5)) * s.get("dim", 0.42)
    img = K.to_img(a)
    draw_counter(img, t, cx, s)
    return K.to_arr(img)


def draw_counter(img, t, cx, s, x=960, y=540):
    v = s["value"]
    v0, v1 = (v if isinstance(v, (list, tuple)) else (0, v))
    ta = cx.R(s.get("at"), cx.t0 + 0.2)
    tb = cx.R(s.get("until"), ta + 1.2)
    if t < ta:
        return
    d = s.get("decimals", 0)
    val = K.roll(t, ta, tb, v0, v1, d)
    num = K.inr(val, d) if s.get("grouping", "indian") == "indian" else (f"{val:,.{d}f}" if d else f"{val:,}")
    p = max(0.01, spring(t, ta))
    c = col(s.get("color", "text"))
    spr = K.glow(K.text(f"{s.get('prefix', '')}{num}{s.get('suffix', '')}", "number", s.get("size", 190), c, track=4),
                 22, (0, 0, 0), 1.0)
    sc = min(1.0, 1700 / spr.width)
    x, y = s.get("x", x), s.get("y", y)
    K.put(img, spr, x, y, sc * min(1, p), min(1, p))
    if s.get("label"):
        lab = K.text(s["label"], "small", 52, col("text"), track=3)
        if s.get("label_shadow"):   # soft black drop shadow only (no box, no outline)
            lab = K.glow(K.shadow(lab, 16, (0, 6), 0.95), 22, (0, 0, 0), 1.6)
        else:
            lab = K.glow(lab, 14, (0, 0, 0), 1.0)
        K.put(img, lab, x, y - 170, 1, eo(prog(t, ta - 0.1, 0.35)))


# ================================================================== LAYERS
def _fade(t, ta, tb, fi=0.3, fo=0.25):
    p = eo(prog(t, ta, fi))
    if tb is not None:
        p *= 1 - eo(prog(t, tb - fo, fo))
    return p


@lru_cache(None)
def caption_sprites(small, big, accent, size=118):
    """approved 'Maratha P3' caption: small cream line above a big glowing serif keyword + underline"""
    bs = K.text(big, "caption", size, accent, track=4)
    bs = K.glow(bs, 18, (0, 0, 0), 1.3)
    ss = K.glow(K.text(small, "small", 46, col("text"), track=2), 10, (0, 0, 0), 1.2) if small else None
    return ss, bs


def layer_caption(img, L, t, cx):
    """small (fact line, 4-6 words) + big (keyword).  pos: center (default, ~2/3 down) | top-left (empty sky).
    color: accent|accent2|loss|#hex.  y to move it."""
    ta, tb = cx.R(L.get("at"), cx.t0 + 0.15), cx.R(L.get("until"), cx.t1 - 0.05)
    p = _fade(t, ta, tb)
    if p <= 0.01:
        return
    acc = col(L.get("color", "accent"))
    ss, bs = caption_sprites(L.get("small", ""), L["big"], acc, L.get("size", 118))
    sc = min(1.0, 1500 / bs.width)
    tl = L.get("pos") == "top-left"
    x = 120 + bs.width * sc / 2 if tl else L.get("x", 960)
    y = L.get("y", 250 if tl else 735)
    bh = bs.height * sc
    if tl:
        K.band(img, y - bh / 2 - 90, y + bh / 2 + 60, None, 0, min(1920, 260 + bs.width * sc))
    else:
        K.band(img, y - bh / 2 - 100, y + bh / 2 + 70)
    # small line slides up, big word settles from 1.06x, underline draws
    if ss:
        K.put(img, ss, x, y - bh / 2 - 12 + 10 * (1 - p), 1, p)
    pb = eo(prog(t, ta + 0.08, 0.35))
    K.put(img, bs, x, y + 22, sc * lerp(1.06, 1.0, pb), min(p, pb))
    pu = eio(prog(t, ta + 0.2, 0.45)) * (p if tb and t > tb - 0.25 else 1)
    if pu > 0:
        k = K.W / 1920
        uw = (bs.width * sc - 120) * pu
        uy = y + 22 + bh / 2 - 30
        d = ImageDraw.Draw(img)
        x0 = x - (bs.width * sc - 120) / 2
        d.line([(x0 * k, uy * k), ((x0 + uw) * k, uy * k)], fill=acc + (int(230 * p),), width=max(1, int(5 * k)))


def layer_punch(img, L, t, cx):
    """punch word dead-centre (~1.2 s) over a dimmed, blurred frame"""
    ta = cx.R(L["at"])
    tb = cx.R(L.get("until"), ta + L.get("dur", 1.2))
    p = _fade(t, ta - 0.05, tb, 0.18, 0.25)
    if p <= 0.01:
        return
    a = K.to_arr(img)
    a = lerp(a, K.blur(a, 10) * 0.35, p)
    img.paste(K.to_img(a))
    acc = col(L.get("color", "accent"))
    spr = K.glow(K.text(L["text"], "punch", L.get("size", 210), acc, track=8), 30, (0, 0, 0), 1.3)
    sc = min(1.0, 1650 / spr.width) * lerp(1.15, 1.0, eo(prog(t, ta, 0.3)))
    K.put(img, spr, 960, 540, sc, p)
    if L.get("shake", True) and ta not in cx.hits:
        cx.hits.append(ta)


def layer_box(img, L, t, cx):
    """label in a semi-transparent black box.  text, x, y, size, color, bar (accent colour bar), anchor"""
    ta, tb = cx.R(L.get("at"), cx.t0 + 0.15), cx.R(L.get("until"), None)
    p = _fade(t, ta, tb)
    if p <= 0.01:
        return
    bar = col(L["bar"]) if L.get("bar") else None
    if L.get("boxless"):
        spr = K.glow(K.shadow(K.text(L["text"], L.get("font", "label"), L.get("size", 48), col(L.get("color", "white")), track=4),
                              12, (0, 5), 0.9), 18, (0, 0, 0), 1.5)
    else:
        spr = K.box(L["text"], L.get("font", "label"), L.get("size", 48), col(L.get("color", "white")), 28, 12, 175, 4, bar)
    K.put(img, spr, L.get("x", 960), L.get("y", 120) + (1 - p) * 16, min(1.0, 1800 / spr.width), p,
          anchor=L.get("anchor", "c"))


def layer_pop(img, L, t, cx):
    """punchy keyword box that springs in (shake on impact)"""
    ta, tb = cx.R(L["at"]), cx.R(L.get("until"), None)
    if t < ta:
        return
    p = max(0.01, spring(t, ta)) * (_fade(t, ta, tb) if tb else 1)
    if L.get("boxless"):
        spr = K.glow(K.shadow(K.text(L["text"], L.get("font", "number"), L.get("size", 100), col(L.get("color", "accent2")), track=5),
                              14, (0, 6), 0.95), 22, (0, 0, 0), 1.6)
    else:
        spr = K.box(L["text"], L.get("font", "number"), L.get("size", 100), col(L.get("color", "accent2")), 30, 12, 225, 5)
    K.put(img, spr, L.get("x", 960), L.get("y", 540), min(1, p) * min(1.0, 1800 / spr.width), min(1, p), rot=L.get("rot", 0))
    if L.get("shake", True) and ta not in cx.hits:
        cx.hits.append(ta)


def layer_stamp(img, L, t, cx):
    """rubber stamp slams in (FALSE / FAILED / ...).  red = loss/danger only"""
    ta = cx.R(L["at"])
    if t < ta:
        return
    p = clamp((t - ta) / 0.12)
    spr = K.stamp(L["text"], L.get("sub", ""), col(L.get("color", "loss")), L.get("size", 200))
    K.put(img, spr, L.get("x", 960), L.get("y", 520), lerp(2.6, 1.0, eo(p)) * L.get("scale", 1.0), min(1, p * 1.6),
          rot=L.get("rot", -8))
    if ta not in cx.hits:
        cx.hits.append(ta)
        cx.flashes.append(ta)


def layer_counter(img, L, t, cx):
    draw_counter(img, t, cx, L, L.get("x", 960), L.get("y", 540))


def layer_source(img, L, t, cx):
    """small source / ILLUSTRATIVE plate, bottom-left by default"""
    ta = cx.R(L.get("at"), cx.t0 + 0.3)
    p = eo(prog(t, ta, 0.4))
    spr = K.text(L.get("text", "ILLUSTRATIVE"), "label", L.get("size", 24), (205, 205, 200), track=5)
    K.put(img, K.glow(spr, 8, (0, 0, 0), 1.0), L.get("x", 70), L.get("y", 1035), 1, p * 0.9, anchor="l")


def layer_dim(img, L, t, cx):
    """darken the frame (quiet beat before a reveal).  at, until, amount"""
    ta, tb = cx.R(L["at"]), cx.R(L.get("until"), cx.t1)
    p = _fade(t, ta, tb, L.get("fade", 0.3), 0.15) * L.get("amount", 0.75)
    if p > 0.01:
        a = K.to_arr(img) * (1 - p)
        img.paste(K.to_img(a))


SHOTS = dict(photo=shot_photo, doc=shot_doc, cards=shot_cards, counter=shot_counter)
LAYERS = dict(caption=layer_caption, punch=layer_punch, box=layer_box, pop=layer_pop, stamp=layer_stamp,
              counter=layer_counter, source=layer_source, dim=layer_dim)


def draw_shot(s, t, cx):
    img = K.to_img(SHOTS[s.get("type", "photo")](s, t, cx))
    # dim layers first, then everything else in listed order
    for L in sorted(s.get("layers", []), key=lambda L: 0 if L["type"] == "dim" else 1):
        LAYERS[L["type"]](img, L, t, cx)
    return K.to_arr(img)
