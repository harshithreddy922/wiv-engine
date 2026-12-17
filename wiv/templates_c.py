"""Templates part C (Rupee/Gold video, Dec 2026): finance pieces drawn on real photos.
  pricetag - jeweller's tag hanging from a real object, its price rolls (e.g. 1,80,000 -> 1,25,000), delta chip
  sms      - bank alert notification lands on a real phone screen, number inside rolls
  meter    - glass gauge: needle slides along a scale (e.g. rupee per dollar 96 -> 92.30), optional marked slice
  trend    - glowing line chart drawn across a photo with a moving head dot, fill and end label
Import registers everything into templates.SHOTS / LAYERS."""
import math
from functools import lru_cache
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import kit as K
import templates as T
from kit import prog, eo, eo5, eio, lerp, clamp, spring, col


def _pt(L, cx, key):
    """single point -> layout px (image fraction unless px: true)"""
    p = L[key]
    if L.get("px") or cx.view is None:
        return tuple(p)
    shp, z, x, y = cx.view
    return K.img_to_screen(shp, z, x, y, p[0], p[1])


def _rounded(w, h, r, fill, outline=None, ow=0):
    im = Image.new("RGBA", (int(w), int(h)), (0, 0, 0, 0))
    ImageDraw.Draw(im).rounded_rectangle([0, 0, w - 1, h - 1], r, fill=fill, outline=outline, width=ow)
    return im


def _shade(c, f):
    return tuple(int(clamp(v * f, 0, 255)) for v in c)


def _grad_rounded(w, h, r, c_top, c_bot, sheen=True):
    """rounded rect with vertical gradient, soft top sheen and a darker bottom edge"""
    w, h = int(max(2, w)), int(max(2, h))
    g = np.linspace(0, 1, h)[:, None, None]
    a = np.array(c_top, np.float32) * (1 - g) + np.array(c_bot, np.float32) * g
    a = np.repeat(a, w, 1)
    if sheen:
        sh = np.exp(-((np.linspace(0, 1, h) - 0.06) / 0.08) ** 2)[:, None, None] * 38
        a = a + sh
    rgba = np.concatenate([np.clip(a, 0, 255), np.full((h, w, 1), 255, np.float32)], 2).astype(np.uint8)
    im = Image.fromarray(rgba, "RGBA")
    m = Image.new("L", (w, h), 0)
    ImageDraw.Draw(m).rounded_rectangle([0, 0, w - 1, h - 1], int(r), fill=255)
    im.putalpha(m)
    return im


def _halo(spr, color=(250, 248, 242), r=10, strength=2.2):
    """light halo behind dark text so patterned boards never cut through it, + faint drop shadow"""
    return K.glow(K.shadow(spr, 6, (0, 3), 0.18), r, color, strength)


def _drop(spr, r=8, off=4, op=0.45):
    """dark soft drop shadow (white text on colour / photos)"""
    return K.shadow(spr, r, (0, off), op)


def _num(v, d, grouping):
    return K.inr(v, d) if grouping == "indian" else (f"{v:,.{d}f}" if d else f"{int(round(v)):,}")


# ================================================================== PRICE TAG
@lru_cache(None)
def _tag_body(w, h):
    """cream card tag with punched hole + subtle paper texture"""
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    notch = int(h * 0.32)
    poly = [(notch, 0), (w - 14, 0), (w - 1, 14), (w - 1, h - 15), (w - 14, h - 1), (notch, h - 1), (0, h // 2)]
    d.polygon(poly, fill=(250, 244, 232, 255))
    rng = np.random.default_rng(7)
    n = (rng.normal(0, 5, (h, w))).astype(np.int16)
    a = np.array(im).astype(np.int16)
    a[..., :3] = np.clip(a[..., :3] + n[..., None], 0, 255)
    im = Image.fromarray(a.astype(np.uint8), "RGBA")
    d = ImageDraw.Draw(im)
    hx, hy, hr = int(notch * 0.62), h // 2, int(h * 0.07)
    d.ellipse([hx - hr, hy - hr, hx + hr, hy + hr], fill=(0, 0, 0, 0))
    d.ellipse([hx - hr - 4, hy - hr - 4, hx + hr + 4, hy + hr + 4], outline=(200, 190, 170, 255), width=3)
    d.line([(notch + 20, 18), (notch + 20, h - 18)], fill=(214, 204, 186, 255), width=2)
    return im, (hx, hy)


def layer_pricetag(img, L, t, cx):
    """hanging price tag.  at_pt [u,v] (where the thread is tied, image fraction), x, y (tag centre, layout px),
    title (small line, e.g. '10 g  ·  24K GOLD'), value [from,to], at, until (roll), prefix '₹', color_end (accent),
    delta {text, at, color}  -> chip under the tag"""
    ta = cx.R(L.get("at"), cx.t0 + 0.2)
    tin = cx.R(L.get("in"), ta - 0.5)
    if t < tin:
        return
    tb = cx.R(L.get("until"), ta + 1.4)
    k = K.W / 1920
    w, h = L.get("w", 620), L.get("h", 300)
    body, (hx, hy) = _tag_body(int(w * k), int(h * k))
    tag = body.copy()
    v0, v1 = L["value"]
    val = K.roll(t, ta, tb, v0, v1, 0) if t >= ta else v0
    done = eo(prog(t, tb - 0.05, 0.3))
    c0, c1 = (40, 44, 46), col(L.get("color_end", "accent"))
    c_dark = tuple(int(lerp(a, b * 0.55, done)) for a, b in zip(c0, c1))
    s_title = K.text(L.get("title", ""), "label", int(34 * k), (110, 100, 86), track=int(4 * k))
    s_num = K.text(f"{L.get('prefix', '₹')}{_num(val, 0, L.get('grouping', 'indian'))}{L.get('suffix', '')}", "number", int(118 * k), c_dark,
                   track=int(2 * k))
    xc = int(h * 0.32 * k) + (tag.width - int(h * 0.32 * k)) // 2 + int(10 * k)
    sc = min(1.0, (tag.width - int(h * 0.32 * k) - int(60 * k)) / s_num.width)
    if sc < 1:
        s_num = s_num.resize((int(s_num.width * sc), int(s_num.height * sc)), Image.LANCZOS)
    tag.alpha_composite(s_title, (xc - s_title.width // 2, int(tag.height * 0.08)))
    tag.alpha_composite(s_num, (xc - s_num.width // 2, int(tag.height * 0.30)))
    # pendulum swing in (spring), small idle sway, kick when the number lands
    pin = eo5(prog(t, tin, 0.55))
    sw = math.exp(-3.2 * max(0, t - tin)) * math.sin(9 * max(0, t - tin)) * 14
    sw += math.sin(t * 1.7) * 1.2 + math.exp(-6 * max(0, t - tb)) * math.sin(14 * max(0, t - tb)) * 5 * (t > tb)
    X, Y = L.get("x", 1300), L.get("y", 520)
    Y += (1 - pin) * -420
    ax, ay = _pt(L, cx, "at_pt") if L.get("at_pt") else (X - w * 0.55, Y - h * 0.9)
    tag = K.shadow(tag, int(16 * k), (0, int(14 * k)), 0.55)
    # thread: from anchor to the hole (hole sits left on the tag, rotated by sway)
    ang = math.radians(sw - 8)
    hole_dx = (hx / k - w / 2)
    hx_s = X + hole_dx * math.cos(ang)
    hy_s = Y - hole_dx * math.sin(ang)
    d = ImageDraw.Draw(img)
    d.line([(ax * k, ay * k), (hx_s * k, hy_s * k)], fill=(235, 228, 214, int(235 * pin)), width=max(1, int(3 * k)))
    tag.putalpha(tag.getchannel("A").point(lambda v: int(v * pin)))
    K.put(img, tag, X, Y, 1 / k, 1.0, rot=sw - 8)
    if L.get("delta"):
        D = L["delta"]
        td = cx.R(D.get("at"), tb)
        if t >= td:
            p = max(0.01, spring(t, td))
            chip = K.box(D["text"], "number", D.get("size", 74), (10, 24, 26), 30, 12, 0, 3)
            bg = _rounded(chip.width, chip.height, int(chip.height * 0.3), col(D.get("color", "accent")) + (240,))
            bg.alpha_composite(chip)
            K.put(img, K.shadow(bg, 14, (0, 10), 0.5), X + D.get("dx", 40), Y + h * 0.62 + D.get("dy", 40),
                  min(1, p), min(1, p))
            if td not in cx.hits:
                cx.hits.append(td)


# ================================================================== BANK SMS
def layer_sms(img, L, t, cx):
    """bank alert on a real phone.  at_pt [u,v] screen centre (image fraction), w (card width px), app ('BANK ALERT'),
    when ('now'), lines [str,...], value {from, to, at, until, prefix, suffix, label}, color (loss), glow (screen glow)"""
    ta = cx.R(L.get("at"), cx.t0 + 0.2)
    if t < ta:
        return
    tb = cx.R(L.get("until"), None)
    fade = T._fade(t, ta, tb, 0.01) if tb else 1.0
    k = K.W / 1920
    X, Y = _pt(L, cx, "at_pt") if L.get("at_pt") else (L.get("x", 960), L.get("y", 400))
    w = L.get("w", 520)
    c = col(L.get("color", "loss"))
    # screen glow pulse behind the card
    if L.get("glow", True):
        gl = Image.new("RGBA", img.size, (0, 0, 0, 0))
        r = w * 0.75 * k
        ImageDraw.Draw(gl).ellipse([X * k - r, Y * k - r * 1.2, X * k + r, Y * k + r * 1.2], fill=c + (int(70 * fade),))
        img.alpha_composite(gl.filter(ImageFilter.GaussianBlur(70 * k)))
    lines = L.get("lines", [])
    s_app = K.text(L.get("app", "BANK ALERT"), "label", 26, (120, 128, 130), track=3)
    s_when = K.text(L.get("when", "now"), "label", 24, (140, 146, 148), track=1)
    s_lines = [K.text(s, "small", 32, (24, 28, 30)) for s in lines]
    V = L.get("value")
    hh = 26 + s_app.height + 8 + sum(s.height - 14 for s in s_lines) + (120 if V else 10) + 20
    card = _rounded(w, hh, 34, (248, 249, 247, 250))
    d = ImageDraw.Draw(card)
    d.ellipse([26, 26, 26 + 44, 26 + 44], fill=c + (255,))
    rs = K.text("₹", "number", 30, (255, 255, 255))
    card.alpha_composite(rs, (48 - rs.width // 2, 48 - rs.height // 2))
    card.alpha_composite(s_app, (84, 22))
    card.alpha_composite(s_when, (w - 30 - s_when.width, 24))
    y = 26 + s_app.height + 4
    for s in s_lines:
        card.alpha_composite(s, (22, y))
        y += s.height - 14
    if V:
        tv0, tv1 = cx.R(V.get("at"), ta + 0.6), cx.R(V.get("until"), ta + 1.6)
        v = K.roll(t, tv0, tv1, V["from"], V["to"], V.get("decimals", 0)) if t >= tv0 else V["from"]
        lab = K.text(V.get("label", "EMI"), "label", 26, (110, 116, 118), track=3)
        s_v = K.text(f"{V.get('prefix', '₹')}{_num(v, V.get('decimals', 0), 'indian')}{V.get('suffix', '')}", "number", 72,
                     c if t >= tv0 else (30, 34, 36), track=1)
        card.alpha_composite(lab, (24, y + 6))
        card.alpha_composite(s_v, (20, y + 6 + lab.height - 18))
        if t >= tv0:
            ar = K.text("▲", "inter", 40, c)
            card.alpha_composite(ar, (26 + s_v.width, y + 6 + lab.height + 4))
    p = max(0.01, spring(t, ta, 10, 16))
    card = K.shadow(card, 22, (0, 18), 0.6)
    K.put(img, card, X, Y - 120 * (1 - min(1, p)), min(1, p) * L.get("scale", 1.0), min(1, p) * fade)
    if ta not in cx.hits and L.get("shake", False):
        cx.hits.append(ta)


# ================================================================== METER (tug gauge)
def layer_meter(img, L, t, cx):
    """glass gauge with a sliding needle.  x, y (centre), w, scale [lo, hi] (left..right values), ticks (step),
    value [from, to], at, until, title ('₹ PER US DOLLAR'), left_label, right_label, decimals,
    slice {from, to, at, label, color}  -> highlighted band on the scale"""
    ta = cx.R(L.get("at"), cx.t0 + 0.2)
    tin = cx.R(L.get("in"), ta - 0.4)
    if t < tin:
        return
    tb = cx.R(L.get("until"), ta + 1.4)
    pin = eo5(prog(t, tin, 0.45))
    k = K.W / 1920
    X, Y, w = L.get("x", 960), L.get("y", 780), L.get("w", 1300)
    h = 230
    lo, hi = L["scale"]
    light = L.get("light", False)
    LN = (40, 52, 58) if light else (230, 236, 232)
    LB = (90, 102, 108) if light else (200, 210, 206)
    panel = _rounded(int(w * k), int(h * k), int(28 * k), (255, 255, 255, 245) if light else (6, 22, 26, 205),
                     (30, 42, 48, 30) if light else (255, 255, 255, 40), max(1, int(2 * k)))
    img_p = panel
    d = ImageDraw.Draw(img_p)
    x0, x1, yl = 70 * k, (w - 70) * k, 150 * k

    def xof(v):
        return x0 + (v - lo) / (hi - lo) * (x1 - x0)
    S = L.get("slice")
    if S and t >= cx.R(S.get("at"), tb):
        ps = eio(prog(t, cx.R(S.get("at"), tb), 0.5))
        sc = col(S.get("color", "accent2"))
        xa, xb = xof(S["from"]), xof(S["to"])
        xb = lerp(xa, xb, ps)
        d.rectangle([min(xa, xb), yl - 30 * k, max(xa, xb), yl + 30 * k], fill=sc + (95,))
        d.line([(min(xa, xb), yl - 30 * k), (max(xa, xb), yl - 30 * k)], fill=sc + (255,), width=max(1, int(3 * k)))
    d.line([(x0, yl), (x1, yl)], fill=LN + (255,), width=max(1, int(4 * k)))
    step = L.get("ticks", 1)
    n = int(round(abs(hi - lo) / step))
    for i in range(n + 1):
        v = lo + (hi - lo) * i / n
        xx = xof(v)
        d.line([(xx, yl - 18 * k), (xx, yl + 18 * k)], fill=LN + (255,), width=max(1, int(3 * k)))
        lab = K.text(f"{v:g}", "label", int(30 * k), LB, track=1)
        img_p.alpha_composite(lab, (int(xx - lab.width / 2), int(yl + 22 * k)))
    if L.get("title"):
        tt = K.text(L["title"], "label", int(30 * k), LN if light else col("text"), track=int(5 * k))
        img_p.alpha_composite(tt, (int(x0 - 18 * k), int(16 * k)))
    for side, key in ((0, "left_label"), (1, "right_label")):
        if L.get(key):
            c2 = col(L.get(key + "_color", "loss" if side == 0 else "accent"))
            tt = K.text(L[key], "label", int(28 * k), c2, track=int(3 * k))
            img_p.alpha_composite(tt, (int(x1 - tt.width + 18 * k) if side else int(x0 - 18 * k), int(60 * k)))
    v0, v1 = L["value"]
    v = lerp(v0, v1, eio(prog(t, ta, tb - ta))) if t >= ta else v0
    xn = xof(v)
    nc = col(L.get("color", "accent"))
    gl = Image.new("RGBA", img_p.size, (0, 0, 0, 0))
    gd = ImageDraw.Draw(gl)
    gd.line([(xn, yl - 60 * k), (xn, yl + 40 * k)], fill=nc + (255,), width=max(1, int(8 * k)))
    gd.ellipse([xn - 14 * k, yl - 14 * k, xn + 14 * k, yl + 14 * k], fill=nc + (255,))
    img_p.alpha_composite(gl.filter(ImageFilter.GaussianBlur(10 * k)))
    img_p.alpha_composite(gl)
    vt = K.text(f"{L.get('prefix', '₹')}{v:.{L.get('decimals', 2)}f}", "number", int(54 * k), nc, track=1)
    if not L.get("hide_value"):
      img_p.alpha_composite(vt, (int(clamp(xn - vt.width / 2, 0, img_p.width - vt.width)), int(yl - 60 * k - vt.height + 8 * k)))
    if S and S.get("label") and t >= cx.R(S.get("at"), tb) + 0.3:
        pl = eo(prog(t, cx.R(S.get("at"), tb) + 0.3, 0.35))
        st = K.box(S["label"], "label", 34, col(S.get("color", "accent2")), 18, 8, 215, 3)
        K.put(img, st, X - w / 2 + (xof(S["from"]) + xof(S["to"])) / 2 / k, Y - h / 2 - 50 + 14 * (1 - pl), 1, pl * pin)
    img_p = K.shadow(img_p, int(20 * k), (0, int(14 * k)), 0.5)
    K.put(img, img_p, X, Y + 60 * (1 - pin), 1 / k, pin)


# ================================================================== TREND LINE
def layer_trend(img, L, t, cx):
    """glowing chart line drawn across a photo.  pts [[u,v],...] (image fractions, or px: true), at, dur,
    color (accent / loss), fill (0..1 under-line tint), width, end_label (text at the head when done), label_dy"""
    ta = cx.R(L.get("at"), cx.t0 + 0.2)
    p = eio(prog(t, ta, L.get("dur", 1.0)))
    if p <= 0:
        return
    tb = cx.R(L.get("until"), None)
    fade = T._fade(t, ta, tb, 0.01) if tb else 1.0
    P = [(_pt({"p": q, "px": L.get("px")}, cx, "p")) for q in L["pts"]]
    # resample to a smooth jagged market line
    seg = []
    for i in range(len(P) - 1):
        for j in range(12):
            u = j / 12
            seg.append((lerp(P[i][0], P[i + 1][0], u), lerp(P[i][1], P[i + 1][1], u)))
    seg.append(P[-1])
    rng = np.random.default_rng(L.get("seed", 4))
    jit = rng.normal(0, L.get("jitter", 9), len(seg))
    jit[0] = jit[-1] = 0
    seg = [(x, y + j) for (x, y), j in zip(seg, jit)]
    m = max(2, int(len(seg) * p))
    Q = seg[:m]
    k = K.W / 1920
    c = col(L.get("color", "accent"))
    lay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    if L.get("fill", 0.22):
        base = max(y for _, y in seg) + 160
        d.polygon([(x * k, y * k) for x, y in Q] + [(Q[-1][0] * k, base * k), (Q[0][0] * k, base * k)],
                  fill=c + (int(255 * L.get("fill", 0.22) * 0.5 * fade),))
    d.line([(x * k, y * k) for x, y in Q], fill=c + (int(255 * fade),), width=max(1, int(L.get("width", 7) * k)), joint="curve")
    g = lay.filter(ImageFilter.GaussianBlur(14 * k))
    img.alpha_composite(g)
    img.alpha_composite(g)
    img.alpha_composite(lay)
    hx, hy = Q[-1]
    pulse = 1 + 0.25 * math.sin(t * 10)
    dot = Image.new("RGBA", img.size, (0, 0, 0, 0))
    r = 13 * k * pulse
    ImageDraw.Draw(dot).ellipse([hx * k - r, hy * k - r, hx * k + r, hy * k + r], fill=(255, 255, 255, int(255 * fade)))
    img.alpha_composite(dot.filter(ImageFilter.GaussianBlur(8 * k)))
    img.alpha_composite(dot)
    if L.get("end_label") and p >= 0.98:
        pl = max(0.01, spring(t, ta + L.get("dur", 1.0)))
        spr = K.text(L["end_label"], "number", L.get("size", 96), c, track=3)
        spr = _halo(spr, (252, 250, 245), 16, 2.6) if L.get("light") else K.glow(spr, 20, (0, 0, 0), 1.3)
        K.put(img, spr, hx + L.get("label_dx", 0), hy + L.get("label_dy", -90), min(1, pl), min(1, pl) * fade)


T.LAYERS.update(pricetag=layer_pricetag, sms=layer_sms, meter=layer_meter, trend=layer_trend)


# ================================================================== LIGHT DATA BOARD (mix of infographic + real photos)
INK = (30, 42, 48)          # slate text on light board
MUTED = (150, 162, 168)     # grey dots / scale


@lru_cache(None)
def _board_bg(w, h, tint, glow1, glow2):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base = np.ones((h, w, 3), np.float32) * (np.array(tint, np.float32) / 255)
    for (gx, gy, c, r) in ((0.18, 0.25, glow1, 0.32), (0.85, 0.8, glow2, 0.3)):
        g = np.exp(-(((xx / w - gx) / r) ** 2 + ((yy / h - gy) / (r * 1.3)) ** 2))[..., None]
        base = base * (1 - 0.22 * g) + (np.array(c, np.float32) / 255) * 0.22 * g
    k = w / 1920
    step = int(88 * k)
    for x in range(0, w, step):
        base[:, x:x + max(1, int(2 * k))] *= 0.955
    for y in range(0, h, step):
        base[y:y + max(1, int(2 * k)), :] *= 0.955
    return np.clip(base, 0, 1)


def _photo_card(n, w, h, focus=(0.5, 0.5), border=10):
    return _photo_card_k(n, w, h, focus, border, K.W)


@lru_cache(None)
def _photo_card_k(n, w, h, focus, border, kw):
    k = kw / 1920
    w2, h2 = int(w * k), int(h * k)
    pic = K.cover(K.photo(n), 1.0, focus[0], focus[1], w2, h2)
    p = K.to_img(pic)
    m = Image.new("L", p.size, 0)
    ImageDraw.Draw(m).rounded_rectangle([0, 0, p.width - 1, p.height - 1], int(22 * k), fill=255)
    p.putalpha(m)
    b = int(border * k)
    im = _rounded(w2 + 2 * b, h2 + 2 * b, int(28 * k), (255, 255, 255, 255))
    im.alpha_composite(p, (b, b))
    return K.shadow(im, int(26 * k), (0, int(18 * k)), 0.28)


@lru_cache(None)
def _ledger_bg(w, h, paper, rule, margin):
    """banker's ledger page: ivory paper grain, faint ruled lines, double margin line, soft edge shading"""
    k = w / 1920
    rng = np.random.default_rng(11)
    base = np.ones((h, w, 3), np.float32) * (np.array(paper, np.float32) / 255)
    fib = rng.normal(0, 1, (h // 3 + 1, w // 3 + 1)).astype(np.float32)
    import cv2
    fib = cv2.resize(cv2.GaussianBlur(fib, (0, 0), 1.2), (w, h))
    base *= (1 + 0.018 * fib[..., None])
    rc = np.array(rule, np.float32) / 255
    step = int(64 * k)
    for y in range(int(150 * k), h, step):
        t_ = max(1, int(2 * k))
        base[y:y + t_] = base[y:y + t_] * 0.55 + rc * 0.45
    mc = np.array(margin, np.float32) / 255
    for x in (int(118 * k), int(128 * k)):
        t_ = max(1, int(2 * k))
        base[:, x:x + t_] = base[:, x:x + t_] * 0.35 + mc * 0.65
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    v = 1 - 0.10 * (((xx / w - 0.5) * 1.6) ** 2 + ((yy / h - 0.45) * 1.8) ** 2)
    light = 1 + 0.05 * np.exp(-(((xx / w - 0.3) / 0.4) ** 2 + ((yy / h - 0.25) / 0.5) ** 2))
    return np.clip(base * v[..., None] * light[..., None], 0, 1)


@lru_cache(None)
def _style_bg(style, w, h, img_n=None):
    """richer board backdrops: frosted (blurred real photo, washed light), guilloche (banknote engraving),
    market (faint candlesticks + bokeh), mesh (soft colour aurora)"""
    import cv2
    k = w / 1920
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    X, Y = xx / w, yy / h
    rng = np.random.default_rng(21)
    if style == "frosted":
        ph = K.cover(K.photo(img_n if img_n is not None else 1, "none"), 1.15, 0.5, 0.5, w, h)
        ph = cv2.GaussianBlur(ph, (0, 0), 20 * k)
        ph = np.clip((ph - ph.mean()) * 1.35 + ph.mean() + 0.12, 0, 1)
        cream = np.array([0.98, 0.96, 0.93], np.float32)
        a = ph * 0.62 + cream * 0.38
        a = a + 0.08 * np.exp(-(((X - 0.25) / 0.35) ** 2 + ((Y - 0.2) / 0.45) ** 2))[..., None]
        # glass streak highlights
        streak = np.exp(-((X - 0.62 + 0.35 * (Y - 0.5)) / 0.04) ** 2) * 0.08
        a = a + streak[..., None]
    elif style == "guilloche":
        a = np.ones((h, w, 3), np.float32) * np.array([0.93, 0.965, 0.95], np.float32)
        a = a * (1 - 0.06 * np.exp(-(((X - 0.5) / 0.5) ** 2 + ((Y - 0.5) / 0.6) ** 2)))[..., None] + 0.03
        lay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(lay)
        for cxp, cyp, R0, n, colr in ((0.86, 0.28, 300, 60, (20, 140, 125)), (0.1, 0.9, 260, 55, (225, 105, 85)), (0.5, 1.25, 520, 40, (60, 130, 160))):
            for j in range(n):
                pts = []
                R = (R0 + j * 7) * k
                for q in range(0, 721):
                    th = q / 720 * 2 * math.pi
                    rr = R * (1 + 0.06 * math.sin(12 * th + j * 0.35) + 0.03 * math.sin(31 * th))
                    pts.append((cxp * w + rr * math.cos(th), cyp * h + rr * math.sin(th)))
                d.line(pts, fill=colr + (95,), width=max(1, int(2 * k)))
        for j in range(26):   # long engraved wave bands
            yb = (0.08 + j * 0.035) * h
            pts = [(x, yb + 14 * k * math.sin(x / (40 * k) + j * 0.6) + 8 * k * math.sin(x / (13 * k))) for x in range(0, w, max(2, int(4 * k)))]
            d.line(pts, fill=(30, 120, 115, 45), width=max(1, int(1.5 * k)))
        a = a * 255
        im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).convert("RGBA")
        im.alpha_composite(lay)
        a = np.asarray(im.convert("RGB")).astype(np.float32) / 255
    elif style == "market":
        top, bot = np.array([0.95, 0.97, 0.97]), np.array([0.99, 0.94, 0.89])
        a = (top * (1 - Y[..., None]) + bot * Y[..., None]).astype(np.float32)
        lay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(lay)
        price = 0.45
        bw = 34 * k
        for i in range(int(w / (bw * 1.7))):
            o = price
            price = clamp(price + rng.normal(0.006, 0.035), 0.2, 0.8)
            c = (20, 160, 120) if price < o else (230, 92, 70)
            x = i * bw * 1.7 + bw
            y0, y1 = sorted([h * (1.05 - o * 1.0), h * (1.05 - price * 1.0)])
            d.line([(x + bw / 2, y0 - 30 * k), (x + bw / 2, y1 + 30 * k)], fill=c + (110,), width=max(1, int(3 * k)))
            d.rectangle([x, y0, x + bw, max(y1, y0 + 6 * k)], fill=c + (120,))
        lay = lay.filter(ImageFilter.GaussianBlur(5 * k))
        gl = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        gd = ImageDraw.Draw(gl)
        for yv in range(int(80 * k), h, int(120 * k)):
            gd.line([(0, yv), (w, yv)], fill=(30, 60, 70, 28), width=max(1, int(2 * k)))
        lay.alpha_composite(gl)
        bok = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        bd = ImageDraw.Draw(bok)
        for _ in range(26):
            r = rng.uniform(20, 90) * k
            x, y = rng.uniform(0, w), rng.uniform(0, h)
            bd.ellipse([x - r, y - r, x + r, y + r], fill=(255, 255, 255, int(rng.uniform(40, 110))))
        bok = bok.filter(ImageFilter.GaussianBlur(10 * k))
        im = Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)).convert("RGBA")
        im.alpha_composite(lay)
        im.alpha_composite(bok)
        a = np.asarray(im.convert("RGB")).astype(np.float32) / 255
    elif style == "marble":
        def fbm(sc, oc=5, seed=3):
            r_ = np.random.default_rng(seed)
            out = np.zeros((h, w), np.float32)
            amp = 1.0
            for o in range(oc):
                gh, gw = max(2, int(h / sc * 2 ** o)), max(2, int(w / sc * 2 ** o))
                out += amp * cv2.resize(r_.random((gh, gw)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
                amp *= 0.5
            return out / 1.9
        n1 = fbm(700 * k, 6, 3)
        v = np.abs(np.sin((X * 3.0 + Y * 5.5 + n1 * 6.5) * math.pi))
        vein = cv2.GaussianBlur(np.clip(1 - v / 0.16, 0, 1) ** 2.2, (0, 0), 3 * k) * 0.8
        v2 = np.abs(np.sin((X * 7 - Y * 2 + fbm(260 * k, 5, 9) * 9) * math.pi))
        vein2 = cv2.GaussianBlur(np.clip(1 - v2 / 0.05, 0, 1), (0, 0), 1.5 * k) * 0.45
        base_c = np.array([0.965, 0.955, 0.94], np.float32)
        a = np.ones((h, w, 3), np.float32) * base_c * (0.97 + 0.05 * fbm(300 * k, 4, 5))[..., None]
        a = a - vein[..., None] * np.array([0.30, 0.27, 0.22]) - vein2[..., None] * np.array([0.18, 0.15, 0.10])
        gold = np.clip(1 - v / 0.015, 0, 1) * (n1 > 0.55)
        a = a * (1 - 0.6 * gold[..., None]) + np.array([0.84, 0.66, 0.32]) * 0.6 * gold[..., None]
        a = a * (1 - 0.12 * (((X - 0.45) * 1.4) ** 2 + ((Y - 0.4) * 1.6) ** 2))[..., None] + 0.03 * np.exp(-(((X - 0.3) / 0.3) ** 2 + ((Y - 0.2) / 0.4) ** 2))[..., None]
    else:   # mesh aurora
        a = np.ones((h, w, 3), np.float32) * np.array([0.98, 0.96, 0.93], np.float32)
        for gx, gy, rx, ry, c in ((0.1, 0.15, 0.45, 0.55, (0.45, 0.86, 0.74)), (0.88, 0.2, 0.4, 0.5, (1.0, 0.74, 0.6)),
                                  (0.55, 1.0, 0.55, 0.42, (0.55, 0.78, 0.95)), (0.98, 0.95, 0.3, 0.35, (1.0, 0.6, 0.58))):
            g = np.exp(-(((X - gx) / rx) ** 2 + ((Y - gy) / ry) ** 2))[..., None]
            a = a * (1 - 0.95 * g) + np.array(c, np.float32) * 0.95 * g
    n = rng.normal(0, 0.012, (h, w, 1)).astype(np.float32)
    return np.clip(a + n, 0, 1)


def shot_board(s, t, cx):
    """light grid board.  tint (#hex bg), glow [c1, c2], zoom [a,b], cards [{img, x, y, w, h, at, rot, focus, until}],
    tag {text, at, bar}  (dark slate label top-left).  Add pill / bars / dots / trend / meter layers with px coords."""
    k = K.W / 1920
    tint = col(s.get("tint", "#EEF3F1"))
    g1, g2 = [col(c) for c in s.get("glow", ["accent", "loss"])]
    st = s.get("style", "ledger")
    if st in ("frosted", "guilloche", "market", "mesh", "marble"):
        a = _style_bg(st, K.W, K.H, s.get("bg_img"))
    elif st == "ledger":
        a = _ledger_bg(K.W, K.H, col(s.get("paper", "#F5F0E6")), col(s.get("rule", "#BFD9D6")), col(s.get("margin", "#E58A7C")))
    else:
        a = _board_bg(K.W, K.H, tint, g1, g2)
    img = K.to_img(a)
    for c in s.get("cards", []):
        ta = cx.R(c.get("at"), cx.t0)
        tb = cx.R(c.get("until"), None)
        p = eo5(prog(t, ta, 0.5))
        if p <= 0:
            continue
        fo = 1 - eo(prog(t, tb - 0.3, 0.3)) if tb else 1
        spr = _photo_card(c["img"], c.get("w", 640), c.get("h", 420), tuple(c.get("focus", (0.5, 0.5))))
        K.put(img, spr, c.get("x", 960), c.get("y", 540) + 80 * (1 - p), (1 / k) * lerp(0.92, 1.0, p), p * fo,
              rot=lerp(c.get("rot", 0) + 4, c.get("rot", 0), p))
    if s.get("tag"):
        tg = s["tag"]
        ta = cx.R(tg.get("at"), cx.t0 + 0.1)
        p = eo(prog(t, ta, 0.35))
        spr = K.box(tg["text"], "label", tg.get("size", 46), (255, 255, 255), 26, 14, 230, 3, col(tg.get("bar", "accent")))
        spr = _slate(spr)
        K.put(img, spr, 70 + 30 * (1 - p), 72, 1, p, anchor="tl")
    out = K.to_arr(img)
    z = _pair(s.get("zoom"), (1.0, 1.04))
    return K.cover(out, lerp(*z, cx.e(t)), *s.get("focus", [0.5, 0.5]))


def _slate(spr):
    """recolour a K.box (black bg) to dark slate"""
    a = np.array(spr).astype(np.float32)
    bgm = (a[..., :3].sum(2) < 40) & (a[..., 3] > 0)
    a[bgm, 0], a[bgm, 1], a[bgm, 2] = 14, 59, 67
    return Image.fromarray(a.astype(np.uint8), "RGBA")


def _pair(v, d):
    return (v, v) if isinstance(v, (int, float)) else tuple(v) if v else d


def layer_pill(img, L, t, cx):
    """big rounded pill with a rolling number (value [a,b]) or text, + optional sub pill.
    x, y, size, color (pill fill), fg, prefix, suffix, decimals, grouping, at, until, sub, sub_at, w (min width)"""
    ta = cx.R(L.get("at"), cx.t0 + 0.2)
    if t < ta:
        return
    tb = cx.R(L.get("until"), ta + 1.0)
    tz = cx.R(L.get("hide"), None)
    fade = T._fade(t, ta, tz, 0.01) if tz else 1.0
    p = max(0.01, spring(t, ta, 9, 15))
    c = col(L.get("color", "accent"))
    fg = col(L.get("fg", "white"))
    if "value" in L:
        v0, v1 = L["value"]
        v = K.roll(t, ta, tb, v0, v1, L.get("decimals", 0))
        txt = f"{L.get('prefix', '')}{_num(v, L.get('decimals', 0), L.get('grouping', 'indian'))}{L.get('suffix', '')}"
    else:
        txt = L["text"]
    size = L.get("size", 130)
    tx = _drop(K.text(txt, "number", size, fg, track=3), 6, 4, 0.35)
    w = max(L.get("w", 0), tx.width + 50)
    h = tx.height - 10
    pill = _grad_rounded(w, h, int(h * 0.32), _shade(c, 1.12), _shade(c, 0.82))
    pill.alpha_composite(tx, ((w - tx.width) // 2, (h - tx.height) // 2))
    pill = K.shadow(pill, 20, (0, 14), 0.32)
    X, Y = L.get("x", 960), L.get("y", 160)
    K.put(img, pill, X, Y, min(1, p), min(1, p) * fade)
    if L.get("sub"):
        ts = cx.R(L.get("sub_at"), ta + 0.35)
        if t >= ts:
            ps = eo(prog(t, ts, 0.35))
            st = _drop(K.text(L["sub"], "label", L.get("sub_size", 50), fg, track=3), 4, 2, 0.3)
            sp = _grad_rounded(max(w * 0.92, st.width + 60), st.height + 6, 22, _shade(c, 1.08), _shade(c, 0.85))
            sp.alpha_composite(st, ((sp.width - st.width) // 2, 3))
            K.put(img, K.shadow(sp, 12, (0, 8), 0.2), X, Y + h / 2 + st.height / 2 + 20 + 12 * (1 - ps), 1, ps * fade)
    if ta not in cx.hits and L.get("shake", False):
        cx.hits.append(ta)


def layer_bars(img, L, t, cx):
    """vertical bars on the board.  x, y (baseline centre), w (total), h (max bar height), max,
    items [{label, value, color, at, text (shown on top, e.g. '₹1.81 L')}], gap"""
    items = L["items"]
    n = len(items)
    W_, H_ = L.get("w", 700), L.get("h", 520)
    gap = L.get("gap", 60)
    bw = (W_ - gap * (n - 1)) / n
    X0, Y = L.get("x", 960) - W_ / 2, L.get("y", 900)
    mx = L.get("max", max(i["value"] for i in items))
    k = K.W / 1920
    d = ImageDraw.Draw(img)
    d.line([((X0 - 30) * k, Y * k), ((X0 + W_ + 30) * k, Y * k)], fill=INK + (220,), width=max(1, int(4 * k)))
    for j, it in enumerate(items):
        ta = cx.R(it.get("at"), cx.t0 + 0.2 + 0.25 * j)
        p = eo5(prog(t, ta, 0.7))
        if p <= 0:
            continue
        c = col(it.get("color", "accent"))
        c2 = col(it["color2"]) if it.get("color2") else _shade(c, 0.62)
        neg = it["value"] < 0
        hh = max(4, H_ * abs(it["value"]) / mx * p)
        x0 = X0 + j * (bw + gap)
        if neg:   # money out: bar hangs below the baseline, darker at the bottom
            bar = _grad_rounded(bw * k, hh * k, 18 * k, _shade(c, 1.05), c2, sheen=False)
        else:
            bar = _grad_rounded(bw * k, hh * k, 18 * k, _shade(c, 1.1), c2)
        bar = K.shadow(bar, int(18 * k), (int(6 * k), int(10 * k)), 0.30)
        K.put(img, bar, x0 + bw / 2, (Y + hh / 2 - 6) if neg else (Y - hh / 2 + 6), 1 / k, 1.0)
        tc = col(it["text_color"]) if it.get("text_color") else _shade(c2, 0.95)
        lab = _halo(K.text(it.get("label", ""), "label", 40, INK, track=3))
        K.put(img, lab, x0 + bw / 2, (Y - 40) if neg else (Y + 42), 1, min(1, p * 2))
        if it.get("text"):
            tt = _halo(K.text(it["text"], "number", L.get("size", 76), tc, track=2), (252, 250, 245), 14, 2.6)
            K.put(img, tt, x0 + bw / 2, (Y + hh + 50) if neg else (Y - hh - 55), 1, eo(prog(t, ta + 0.4, 0.3)))


def layer_dots(img, L, t, cx):
    """waffle of n dots in a grid, groups recolour dots (scattered or in order).  x, y (centre), cols, r, gap,
    base (colour), groups [{count, color, at, label, label_x, label_y}], scatter (true), seed, at (dots appear)"""
    n, cols = L.get("n", 55), L.get("cols", 11)
    r, gap = L.get("r", 26), L.get("gap", 18)
    rows = math.ceil(n / cols)
    W_ = cols * 2 * r + (cols - 1) * gap
    H_ = rows * 2 * r + (rows - 1) * gap
    X0, Y0 = L.get("x", 960) - W_ / 2 + r, L.get("y", 600) - H_ / 2 + r
    ta = cx.R(L.get("at"), cx.t0 + 0.2)
    order = list(range(n))
    if L.get("scatter", True):
        np.random.default_rng(L.get("seed", 2)).shuffle(order)
    colors = [col(L.get("base", MUTED))] * n
    flip = [None] * n
    idx = 0
    for g in L.get("groups", []):
        tg = cx.R(g.get("at"))
        for q in range(g["count"]):
            if idx < n:
                colors_i = order[idx] if g.get("scatter", True) else idx
                flip[colors_i] = (tg + 0.012 * q, col(g.get("color", "loss")))
                idx += 1
    k = K.W / 1920
    lay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    for i in range(n):
        rr, cc = divmod(i, cols)
        p = eo5(prog(t, ta + 0.008 * i, 0.3))
        if p <= 0:
            continue
        c = colors[i]
        rad = r * p
        if flip[i] and t >= flip[i][0]:
            pf = prog(t, flip[i][0], 0.25)
            c = tuple(int(lerp(a, b, eo(pf))) for a, b in zip(c, flip[i][1]))
            rad = r * (1 + 0.35 * math.sin(math.pi * pf))
        x, y = X0 + cc * (2 * r + gap), Y0 + rr * (2 * r + gap)
        d.ellipse([(x - rad) * k, (y - rad) * k, (x + rad) * k, (y + rad) * k], fill=c + (255,))
    sh = lay.filter(ImageFilter.GaussianBlur(5 * k))
    sh = Image.merge("RGBA", (*[Image.new("L", sh.size, 0)] * 3, sh.getchannel("A").point(lambda v: int(v * 0.28))))
    img.alpha_composite(sh, (0, int(5 * k)))
    img.alpha_composite(lay)
    for g in L.get("groups", []):
        if g.get("label"):
            tg = cx.R(g.get("at"))
            pl = eo(prog(t, tg + 0.25, 0.35))
            if pl > 0:
                spr = _drop(K.box(g["label"], "label", g.get("label_size", 44), (255, 255, 255), 24, 10, 0, 3), 4, 2, 0.3)
                cc_ = col(g.get("color", "loss"))
                bg = _grad_rounded(spr.width, spr.height, 14, _shade(cc_, 1.1), _shade(cc_, 0.8))
                bg.alpha_composite(spr)
                K.put(img, K.shadow(bg, 12, (0, 8), 0.2), g.get("label_x", 960), g.get("label_y", 200) + 12 * (1 - pl), 1, pl)
    if L.get("legend"):
        lg = _halo(K.text(L["legend"], "label", 34, INK, track=3))
        K.put(img, lg, L.get("x", 960), Y0 + H_ + 10, 1, eo(prog(t, ta + 0.3, 0.4)))


def layer_text(img, L, t, cx):
    """plain dark text on the board: text, x, y, size, color (default slate), font, at, anchor"""
    ta = cx.R(L.get("at"), cx.t0 + 0.15)
    p = eo(prog(t, ta, 0.35))
    if p <= 0:
        return
    tb = cx.R(L.get("until"), None)
    p *= T._fade(t, ta, tb, 0.01) if tb else 1
    spr = _halo(K.text(L["text"], L.get("font", "label"), L.get("size", 48), col(L["color"]) if L.get("color") else INK,
                       track=L.get("track", 3)))
    K.put(img, spr, L.get("x", 960), L.get("y", 540) + 14 * (1 - p), 1, p, anchor=L.get("anchor", "c"))


T.SHOTS.update(board=shot_board)
T.LAYERS.update(pill=layer_pill, bars=layer_bars, dots=layer_dots, text=layer_text)


# ================================================================== MONEY TRAIL (coin travels along arcs between stops)
def layer_trail(img, L, t, cx):
    """pts [[x,y],...] layout px stops; times [t1, t2, ...] when the coin leaves stop i (anchors); dur (per hop);
    lift (arc height px); color (path); coin (text on coin, '₹'); coin_color"""
    P = [tuple(p) for p in L["pts"]]
    times = [cx.R(a) for a in L["times"]]
    dur = L.get("dur", 0.7)
    lift = L.get("lift", 160)
    k = K.W / 1920
    c = col(L.get("color", "#0E8F7A"))
    if t < cx.R(L.get("in"), times[0] - 0.05):
        return
    if L.get("until") and t > cx.R(L["until"]):
        return

    def arc(a, b, n=60):
        mx, my = (a[0] + b[0]) / 2, min(a[1], b[1]) - lift
        return [((1 - u) ** 2 * a[0] + 2 * (1 - u) * u * mx + u * u * b[0],
                 (1 - u) ** 2 * a[1] + 2 * (1 - u) * u * my + u * u * b[1]) for u in np.linspace(0, 1, n)]
    lay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    head = P[0]
    for i in range(len(P) - 1):
        seg = arc(P[i], P[i + 1])
        # faint dashed guide for the whole hop once the trail has started
        for j in range(0, len(seg) - 1, 4):
            d.line([(seg[j][0] * k, seg[j][1] * k), (seg[j + 1][0] * k, seg[j + 1][1] * k)], fill=c + (70,), width=max(1, int(4 * k)))
        if i < len(times) and t >= times[i]:
            p = eio(prog(t, times[i], dur))
            m = max(2, int(len(seg) * p))
            d.line([(x * k, y * k) for x, y in seg[:m]], fill=c + (255,), width=max(1, int(7 * k)), joint="curve")
            head = seg[m - 1]
    g = lay.filter(ImageFilter.GaussianBlur(8 * k))
    img.alpha_composite(g)
    img.alpha_composite(lay)
    # stop markers
    for i, pnt in enumerate(P):
        reached = i == 0 or (i - 1 < len(times) and t >= times[i - 1] + dur)
        r = (14 if reached else 9) * k
        mk = Image.new("RGBA", img.size, (0, 0, 0, 0))
        ImageDraw.Draw(mk).ellipse([pnt[0] * k - r, pnt[1] * k - r, pnt[0] * k + r, pnt[1] * k + r],
                                    fill=(c if reached else (170, 180, 182)) + (255,), outline=(255, 255, 255, 255), width=max(1, int(4 * k)))
        img.alpha_composite(mk)
    # the coin
    cc = col(L.get("coin_color", "#1DB386"))
    R = int(46 * k)
    coin = _grad_rounded(2 * R, 2 * R, R, _shade(cc, 1.15), _shade(cc, 0.75))
    ImageDraw.Draw(coin).ellipse([3, 3, 2 * R - 4, 2 * R - 4], outline=(255, 255, 255, 200), width=max(1, int(3 * k)))
    tx = _drop(K.text(L.get("coin", "₹"), "number", int(56 * k), (255, 255, 255)), 3, 2, 0.4)
    coin.alpha_composite(tx, (R - tx.width // 2, R - tx.height // 2))
    coin = K.shadow(coin, int(12 * k), (0, int(8 * k)), 0.35)
    spin = math.sin(t * 6) * 0.08
    K.put(img, coin, head[0], head[1], (1 / k) * (1 + spin), 1.0)


T.LAYERS.update(trail=layer_trail)


# ================================================================== SPLIT BAR (one total, filled by parts)
def layer_splitbar(img, L, t, cx):
    """horizontal bar of a total split into parts.  x, y (left, centre-y), w, h, total, title, in,
    segs [{value, color, at, dur, label, label_side (above|below), text (value text)}]"""
    tin = cx.R(L.get("in"), cx.t0 + 0.15)
    pin = eo5(prog(t, tin, 0.45))
    if pin <= 0:
        return
    k = K.W / 1920
    X, Y, W_, H_ = L.get("x", 160), L.get("y", 560), L.get("w", 1200), L.get("h", 150)
    tot = L["total"]
    # empty track
    tr = _rounded(int(W_ * k), int(H_ * k), int(H_ * 0.28 * k), (255, 255, 255, 235), (30, 42, 48, 50), max(1, int(3 * k)))
    tr = K.shadow(tr, int(16 * k), (0, int(10 * k)), 0.22)
    K.put(img, tr, X + W_ / 2, Y + 40 * (1 - pin), 1 / k, pin)
    if L.get("title"):
        tt = _halo(K.text(L["title"], "label", 40, INK, track=4))
        K.put(img, tt, X + tt.width / (2 * k), Y - H_ / 2 - 50, 1, pin)
    x = X
    for j, s in enumerate(L.get("segs", [])):
        ta = cx.R(s.get("at"))
        p = eio(prog(t, ta, s.get("dur", 0.9)))
        full = W_ * s["value"] / tot
        if p > 0:
            c = col(s.get("color", "loss"))
            ww = max(6, full * p)
            seg = _grad_rounded(ww * k, (H_ - 16) * k, int((H_ - 16) * 0.24 * k), _shade(c, 1.1), _shade(c, 0.78))
            K.put(img, seg, x + 8 + ww / 2 - (8 if j else 0), Y, 1 / k, 1.0)
            if s.get("label"):
                pl = eo(prog(t, ta + s.get("dur", 0.9) * 0.6, 0.35))
                lab = _halo(K.text(s["label"], "number", s.get("size", 52), _shade(c, 0.8), track=3), (252, 250, 245), 14, 2.6)
                up = s.get("label_side", "above") == "above"
                lx = clamp(x + full / 2, 40 + lab.width / (2 * k), K.W / k - 40 - lab.width / (2 * k))
                ly, vy = (Y - H_ / 2 - 125, Y - H_ / 2 - 58) if up else (Y + H_ / 2 + 58, Y + H_ / 2 + 125)
                K.put(img, lab, lx, ly, 1, pl)
                if s.get("text"):
                    vt = _halo(K.text(s["text"], "label", 42, INK, track=3))
                    K.put(img, vt, lx, vy, 1, pl)
        x += full


T.LAYERS.update(splitbar=layer_splitbar)


# ================================================================== LOAN GAUGE (gold loan LTV)
def _ltv_dial(r, frac, limit, ccur, k, t_blink=0.0):
    """semicircle dial 0..100 %, filled arc up to frac, dashed limit mark. r = radius px (already scaled)"""
    S = 2
    R = int(r * S)
    pad = int(40 * k * S)
    W_, H_ = 2 * R + 2 * pad, R + 2 * pad
    im = Image.new("RGBA", (W_, H_), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    cx_, cy_ = W_ // 2, R + pad
    th = int(46 * k * S)
    box = [cx_ - R, cy_ - R, cx_ + R, cy_ + R]
    d.arc(box, 180, 360, fill=(214, 222, 220, 255), width=th)                     # track
    if frac > 0.002:
        a1 = 180 + 180 * min(1.0, frac)
        lim_a = 180 + 180 * limit
        d.arc(box, 180, min(a1, lim_a), fill=(43, 211, 159, 255), width=th)      # safe part (mint)
        if a1 > lim_a:
            d.arc(box, lim_a, a1, fill=ccur + (255,), width=th)                   # over the limit (coral)
    # limit mark: dashed radial line through the track
    la = math.radians(180 + 180 * limit)
    for i in range(7):
        r0 = R - th * 0.9 + i * th * 0.32
        r1 = r0 + th * 0.18
        d.line([(cx_ + r0 * math.cos(la), cy_ + r0 * math.sin(la)), (cx_ + r1 * math.cos(la), cy_ + r1 * math.sin(la))],
               fill=(30, 42, 48, 255), width=int(5 * k * S))
    # needle
    na = math.radians(180 + 180 * min(1.0, frac))
    nl = R - th * 0.5
    nc = ccur if frac > limit + 0.005 else (30, 42, 48)
    d.line([(cx_, cy_), (cx_ + nl * math.cos(na), cy_ + nl * math.sin(na))], fill=nc + (255,), width=int(10 * k * S))
    hr = int(22 * k * S)
    d.ellipse([cx_ - hr, cy_ - hr, cx_ + hr, cy_ + hr], fill=nc + (255,))
    im = im.resize((W_ // S, H_ // S), Image.LANCZOS)
    return im, (cx_ // S, cy_ // S), (la, R / S)


def layer_loangauge(img, L, t, cx):
    """gold-loan LTV panel for light boards.  x, y (panel centre), in, gold [from, to] (lakh), loan (lakh),
    gold_at, loan_at, dial_at (needle sweeps 0 -> loan/gold), fall_at, fall_until (gold value from -> to),
    limit (0.75), limit_label ('RBI LIMIT 75%'), max (bar scale, lakh), bar_w, dial_r.
    The dial always shows loan / gold, so it turns coral by itself once the gold bar shrinks."""
    tin = cx.R(L.get("in"), cx.t0 + 0.15)
    pin = eo5(prog(t, tin, 0.45))
    if pin <= 0:
        return
    k = K.W / 1920
    X, Y = L.get("x", 1330), L.get("y", 600)
    BW = L.get("bar_w", 640)
    mx = L.get("max", 16)
    g0, g1 = L["gold"]
    loan = L["loan"]
    lim = L.get("limit", 0.75)
    RED = col("loss")
    tfa, tfb = cx.R(L.get("fall_at"), 1e9), cx.R(L.get("fall_until"), None)
    tfb = tfb if tfb is not None else tfa + 1.2
    pf = eio(prog(t, tfa, tfb - tfa))
    gold = lerp(g0, g1, pf)
    lx = X - BW / 2 - 40                      # left edge of bars (layout px)
    rows = [("GOLD VALUE", L.get("gold_at"), gold, "#2BD39F", "#0A7A5A", 0),
            ("LOAN", L.get("loan_at"), loan, "#3E7480", "#173B43", 1)]
    y0 = Y - 330
    for lab, at, val, c1, c2, j in rows:
        ta = cx.R(at, tin + 0.2 + 0.3 * j)
        p = eo5(prog(t, ta, 0.7))
        yy = y0 + j * 150
        tl = _halo(K.text(lab, "label", 34, INK, track=4))
        K.put(img, tl, lx + tl.width / (2 * k), yy - 62, 1, pin)
        trk = _rounded(int(BW * k), int(70 * k), int(20 * k), (255, 255, 255, 200), (30, 42, 48, 40), max(1, int(2 * k)))
        K.put(img, trk, lx + BW / 2, yy, 1 / k, pin)
        if p <= 0:
            continue
        if j == 0 and pf > 0:                  # ghost of the old value + coral fill as gold falls
            gw = BW * g0 / mx
            gh = Image.new("RGBA", (int(gw * k), int(70 * k)), (0, 0, 0, 0))
            gd = ImageDraw.Draw(gh)
            for xx in range(0, int(gw * k), int(22 * k)):
                gd.line([(xx, 2), (min(xx + 11 * k, gw * k - 2), 2)], fill=RED + (200,), width=max(1, int(3 * k)))
                gd.line([(xx, 70 * k - 3), (min(xx + 11 * k, gw * k - 2), 70 * k - 3)], fill=RED + (200,), width=max(1, int(3 * k)))
            gd.line([(gw * k - 2, 0), (gw * k - 2, 70 * k)], fill=RED + (200,), width=max(1, int(3 * k)))
            K.put(img, gh, lx + gw / 2, yy, 1 / k, min(1, pf * 2))
            c1 = tuple(int(lerp(a, b, pf)) for a, b in zip(col(c1), (242, 86, 63)))
            c2 = tuple(int(lerp(a, b, pf)) for a, b in zip(col(c2), (184, 48, 31)))
        else:
            c1, c2 = col(c1), col(c2)
        ww = max(8, BW * val / mx * p)
        bar = _grad_rounded(ww * k, 70 * k, 20 * k, _shade(c1, 1.08), c2)
        bar = K.shadow(bar, int(14 * k), (int(4 * k), int(8 * k)), 0.30)
        K.put(img, bar, lx + ww / 2, yy, 1 / k, 1.0)
        vt = _halo(K.text(f"₹{val * p:.1f} L".replace(".0 L", " L"), "number", 56, _shade(c2, 0.95), track=2), (252, 250, 245), 12, 2.6)
        K.put(img, vt, min(lx + ww + 20 + vt.width / (2 * k), 1890 - vt.width / (2 * k)), yy, 1, min(1, p * 2))
    # dial
    td = cx.R(L.get("dial_at"), 1e9)
    if t >= td - 0.3:
        pd = eo5(prog(t, td - 0.3, 0.4))
        sw = eio(prog(t, td, 0.9))
        frac = loan / gold * sw
        r = L.get("dial_r", 230)
        dial, (dcx, dcy), (la, Rr) = _ltv_dial(r * k, frac, lim, RED, k)
        DX, DY = X, Y + 280
        K.put(img, dial, DX - (dcx - dial.width / 2) / k, DY - (dcy - dial.height / 2) / k, 1 / k, pd)
        over = frac > lim + 0.005
        vc = RED if over else (10, 122, 90)
        vt = _halo(K.text(f"{frac * 100:.0f}%", "number", 110, vc, track=2), (252, 250, 245), 14, 2.6)
        K.put(img, vt, DX, DY - 95, 1, pd)
        st = _halo(K.text("LOAN ÷ GOLD VALUE", "label", 30, (74, 90, 96), track=4))
        K.put(img, st, DX, DY + 58, 1, pd)
        # limit label at the dashed mark
        ll = _halo(K.text(L.get("limit_label", "RBI LIMIT 75%"), "label", 30, INK, track=3))
        lxp = DX + (Rr + 60 * k) * math.cos(la) / k
        lyp = DY + (Rr + 60 * k) * math.sin(la) / k
        K.put(img, ll, lxp + 40, lyp - 10, 1, pd)


T.LAYERS.update(loangauge=layer_loangauge)


# ================================================================== FUEL PUMP PRICE DISPLAY (petrol part)
def layer_pumpdisplay(img, L, t, cx):
    """fuel-pump LED price panel: teal header, dark LED window with unlit '888.88' ghost digits and glowing
    rolling price, unit tag, footer line; optional 'stuck' chip that slams in under it.
    x, y (centre), w (620), in, at, until, value [from,to], decimals (2), title, unit, footer,
    led (#FFB03A), stuck {text, at, color}"""
    tin = cx.R(L.get("in"), cx.t0 + 0.15)
    pin = eo5(prog(t, tin, 0.5))
    if pin <= 0:
        return
    k = 1.0  # build in layout px; K.put scales to output
    X, Y, Wd = L.get("x", 1380), L.get("y", 420), L.get("w", 620)
    d = L.get("decimals", 2)
    v0, v1 = L.get("value", [0, 0])
    ta = cx.R(L.get("at"), tin + 0.3)
    v = K.roll(t, ta, cx.R(L.get("until"), ta + 1.0), v0, v1, d) if t >= ta else v0
    led = col(L.get("led", "#FFB03A"))
    fnt = "led" if "led" in K.EXTRA_FONTS else "number"
    nd = len(f"{v1:.{d}f}")
    fs = L.get("size", 132)
    ghost = K.text("8" * (nd - d - 1) + "." + "8" * d, fnt, fs, (60, 34, 10))
    s = f"{v:.{d}f}".rjust(nd)
    num = K.glow(K.text(s, fnt, fs, led), 16, led, 1.6)
    Hh, Hw = 74, 230
    Hl = 190
    Ht = Hh + Hl + 96
    W_ = int(Wd * k)
    panel = _grad_rounded(W_, int(Ht * k), int(26 * k), (34, 52, 56), (14, 22, 25))
    hdr = _grad_rounded(W_ - int(20 * k), int(Hh * k), int(18 * k), (20, 140, 132), (8, 92, 90))
    ht = _drop(K.text(L.get("title", "PETROL"), "label", 46, (255, 255, 255), track=6), 4, 2, 0.35)
    hdr.alpha_composite(ht, ((hdr.width - ht.width) // 2, (hdr.height - ht.height) // 2))
    panel.alpha_composite(hdr, (int(10 * k), int(10 * k)))
    win = _rounded(W_ - int(40 * k), int(Hl * k), int(14 * k), (6, 10, 10, 255), (90, 110, 110, 120), max(1, int(2 * k)))
    gx = (win.width - ghost.width) // 2
    gy = (win.height - ghost.height) // 2
    win.alpha_composite(ghost, (gx, gy))
    win.alpha_composite(num, (gx - (num.width - ghost.width) // 2, gy - (num.height - ghost.height) // 2))
    # glass sheen
    sh = Image.new("RGBA", win.size, (0, 0, 0, 0))
    ImageDraw.Draw(sh).polygon([(0, 0), (int(win.width * 0.45), 0), (int(win.width * 0.3), win.height), (0, win.height)], fill=(255, 255, 255, 14))
    win.alpha_composite(sh)
    panel.alpha_composite(win, (int(20 * k), int((Hh + 22) * k)))
    if L.get("footer"):
        ft = K.text(L["footer"], "label", 30, (190, 210, 206), track=4)
        panel.alpha_composite(ft, ((W_ - ft.width) // 2, int((Hh + Hl + 32) * k) + (int(52 * k) - ft.height) // 2))
    panel = K.shadow(panel, int(24 * k), (0, int(16 * k)), 0.5)
    K.put(img, panel, X, Y + 50 * (1 - pin), 1, pin)
    st = L.get("stuck")
    if st:
        ts = cx.R(st.get("at"))
        if t >= ts:
            p = max(0.01, spring(t, ts, 10, 14))
            c = col(st.get("color", "loss"))
            tx = _drop(K.text(st.get("text", "UNCHANGED"), "number", 64, (255, 255, 255), track=4), 5, 3, 0.35)
            chip = _grad_rounded(tx.width + 60, tx.height - 4, 22, _shade(c, 1.1), _shade(c, 0.8))
            chip.alpha_composite(tx, (30, -2))
            K.put(img, K.shadow(chip, 14, (0, 10), 0.35), X, Y + Ht / 2 + 70, min(1.0, p), min(1.0, p), rot=-3)
            if ts not in cx.hits:
                cx.hits.append(ts)


T.LAYERS.update(pumpdisplay=layer_pumpdisplay)
