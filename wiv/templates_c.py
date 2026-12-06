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
    panel = _rounded(int(w * k), int(h * k), int(28 * k), (6, 22, 26, 205), (255, 255, 255, 40), max(1, int(2 * k)))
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
    d.line([(x0, yl), (x1, yl)], fill=(230, 236, 232, 255), width=max(1, int(4 * k)))
    step = L.get("ticks", 1)
    n = int(round(abs(hi - lo) / step))
    for i in range(n + 1):
        v = lo + (hi - lo) * i / n
        xx = xof(v)
        d.line([(xx, yl - 18 * k), (xx, yl + 18 * k)], fill=(230, 236, 232, 255), width=max(1, int(3 * k)))
        lab = K.text(f"{v:g}", "label", int(30 * k), (200, 210, 206), track=1)
        img_p.alpha_composite(lab, (int(xx - lab.width / 2), int(yl + 22 * k)))
    if L.get("title"):
        tt = K.text(L["title"], "label", int(30 * k), col("text"), track=int(5 * k))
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
