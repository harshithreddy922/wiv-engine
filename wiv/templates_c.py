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
    s_num = K.text(f"{L.get('prefix', '₹')}{_num(val, 0, L.get('grouping', 'indian'))}", "number", int(118 * k), c_dark,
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
        spr = K.glow(K.text(L["end_label"], "number", L.get("size", 96), c, track=3), 20, (0, 0, 0), 1.3)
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


def shot_board(s, t, cx):
    """light grid board.  tint (#hex bg), glow [c1, c2], zoom [a,b], cards [{img, x, y, w, h, at, rot, focus, until}],
    tag {text, at, bar}  (dark slate label top-left).  Add pill / bars / dots / trend / meter layers with px coords."""
    k = K.W / 1920
    tint = col(s.get("tint", "#EEF3F1"))
    g1, g2 = [col(c) for c in s.get("glow", ["accent", "loss"])]
    if s.get("style", "ledger") == "ledger":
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
    tx = K.text(txt, "number", size, fg, track=3)
    w = max(L.get("w", 0), tx.width + 70)
    h = tx.height + 10
    pill = _rounded(w, h, int(h * 0.32), c + (255,))
    pill.alpha_composite(tx, ((w - tx.width) // 2, (h - tx.height) // 2))
    pill = K.shadow(pill, 18, (0, 12), 0.25)
    X, Y = L.get("x", 960), L.get("y", 160)
    K.put(img, pill, X, Y, min(1, p), min(1, p) * fade)
    if L.get("sub"):
        ts = cx.R(L.get("sub_at"), ta + 0.35)
        if t >= ts:
            ps = eo(prog(t, ts, 0.35))
            st = K.text(L["sub"], "label", L.get("sub_size", 50), fg, track=3)
            sp = _rounded(max(w * 0.92, st.width + 60), st.height + 6, 22, c + (235,))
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
    for j, it in enumerate(items):
        ta = cx.R(it.get("at"), cx.t0 + 0.2 + 0.25 * j)
        p = eo5(prog(t, ta, 0.7))
        if p <= 0:
            continue
        c = col(it.get("color", "accent"))
        hh = H_ * it["value"] / mx * p
        x0 = X0 + j * (bw + gap)
        d.rounded_rectangle([x0 * k, (Y - hh) * k, (x0 + bw) * k, Y * k], int(18 * k), fill=c + (255,))
        lab = K.text(it.get("label", ""), "label", 40, INK, track=3)
        K.put(img, lab, x0 + bw / 2, Y + 40, 1, min(1, p * 2))
        if it.get("text"):
            tt = K.text(it["text"], "number", L.get("size", 76), c, track=2)
            K.put(img, tt, x0 + bw / 2, Y - hh - 55, 1, eo(prog(t, ta + 0.4, 0.3)))
    d.line([((X0 - 30) * k, Y * k), ((X0 + W_ + 30) * k, Y * k)], fill=INK + (200,), width=max(1, int(4 * k)))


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
    img.alpha_composite(K.shadow(lay, int(6 * k), (0, int(4 * k)), 0.12) if False else lay)
    for g in L.get("groups", []):
        if g.get("label"):
            tg = cx.R(g.get("at"))
            pl = eo(prog(t, tg + 0.25, 0.35))
            if pl > 0:
                spr = K.box(g["label"], "label", g.get("label_size", 44), (255, 255, 255), 24, 10, 0, 3)
                bg = _rounded(spr.width, spr.height, 14, col(g.get("color", "loss")) + (255,))
                bg.alpha_composite(spr)
                K.put(img, K.shadow(bg, 12, (0, 8), 0.2), g.get("label_x", 960), g.get("label_y", 200) + 12 * (1 - pl), 1, pl)
    if L.get("legend"):
        lg = K.text(L["legend"], "label", 34, INK, track=3)
        K.put(img, lg, L.get("x", 960), Y0 + H_ + 10, 1, eo(prog(t, ta + 0.3, 0.4)))


def layer_text(img, L, t, cx):
    """plain dark text on the board: text, x, y, size, color (default slate), font, at, anchor"""
    ta = cx.R(L.get("at"), cx.t0 + 0.15)
    p = eo(prog(t, ta, 0.35))
    if p <= 0:
        return
    tb = cx.R(L.get("until"), None)
    p *= T._fade(t, ta, tb, 0.01) if tb else 1
    spr = K.text(L["text"], L.get("font", "label"), L.get("size", 48), col(L["color"]) if L.get("color") else INK,
                 track=L.get("track", 3))
    K.put(img, spr, L.get("x", 960), L.get("y", 540) + 14 * (1 - p), 1, p, anchor=L.get("anchor", "c"))


T.SHOTS.update(board=shot_board)
T.LAYERS.update(pill=layer_pill, bars=layer_bars, dots=layer_dots, text=layer_text)
