"""Templates part B: graphics drawn ON the real image + map / split / typed / quiet / title / endcard / cutout shots.
Points for on-image layers are IMAGE fractions [u, v] of the shot's photo (they follow the push/pan),
or layout pixels if the layer has `px: true`.  Import registers everything into templates.SHOTS / LAYERS."""
import math
from functools import lru_cache
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFilter
import kit as K
import templates as T
from kit import prog, eo, eo5, eio, lerp, clamp, spring, col


def _pts(L, cx, key="pts"):
    """-> layout px points"""
    P = L[key]
    if L.get("px") or cx.view is None:
        return [tuple(p) for p in P]
    shp, z, x, y = cx.view
    return [K.img_to_screen(shp, z, x, y, p[0], p[1]) for p in P]


def _glow_layer(img, draw_fn, color, width, glow_r=14, alpha=1.0):
    """draw lines on a transparent layer, add soft glow, composite"""
    k = K.W / 1920
    lay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw_fn(ImageDraw.Draw(lay), k, max(1, int(width * k)))
    g = lay.filter(ImageFilter.GaussianBlur(glow_r * k))
    for im_ in (g, g, lay):
        if alpha < 1:
            im_ = im_.copy()
            im_.putalpha(im_.getchannel("A").point(lambda v: int(v * alpha)))
        img.alpha_composite(im_)


def _partial(pts, p, closed=False):
    """polyline truncated at fraction p of its length"""
    P = list(pts) + ([pts[0]] if closed else [])
    seg = [math.dist(P[i], P[i + 1]) for i in range(len(P) - 1)]
    tot, out, acc = sum(seg) * p, [P[0]], 0.0
    for i, d in enumerate(seg):
        if acc + d >= tot:
            u = (tot - acc) / d if d else 0
            out.append((lerp(P[i][0], P[i + 1][0], u), lerp(P[i][1], P[i + 1][1], u)))
            return out
        acc += d
        out.append(P[i + 1])
    return out


def _dashed(d, P, k, w, fill, dash=26, gap=16):
    for i in range(len(P) - 1):
        (x0, y0), (x1, y1) = P[i], P[i + 1]
        L_ = math.dist(P[i], P[i + 1])
        n = int(L_ // (dash + gap)) + 1
        for j in range(n):
            a, b = j * (dash + gap) / max(L_, 1e-6), min(1, (j * (dash + gap) + dash) / max(L_, 1e-6))
            if a >= 1:
                break
            d.line([(lerp(x0, x1, a) * k, lerp(y0, y1, a) * k), (lerp(x0, x1, b) * k, lerp(y0, y1, b) * k)], fill=fill, width=w)


# ================================================================== ON-IMAGE LAYERS
def layer_outline(img, L, t, cx):
    """glowing outline traced around a real object/area.  pts (image fractions), closed (default true), color,
    width, dashed, fill (0..1 tint inside), at, dur (draw time)"""
    ta, tb = cx.R(L.get("at"), cx.t0 + 0.2), cx.R(L.get("until"), None)
    p = eio(prog(t, ta, L.get("dur", 0.8)))
    if p <= 0:
        return
    fade = T._fade(t, ta, tb, 0.01) if tb else 1.0
    c = col(L.get("color", "accent"))
    P = _pts(L, cx)
    closed = L.get("closed", True)
    Q = _partial(P, p, closed)

    def dr(d, k, w):
        if L.get("fill") and p >= 1 and closed:
            d.polygon([(x * k, y * k) for x, y in P], fill=c + (int(255 * L["fill"] * fade),))
        if L.get("dashed"):
            _dashed(d, Q, k, w, c + (255,))
        else:
            d.line([(x * k, y * k) for x, y in Q], fill=c + (255,), width=w, joint="curve")
    _glow_layer(img, dr, c, L.get("width", 6), 14, fade)


def layer_ticks(img, L, t, cx):
    """measurement ticks along a real object: from [u,v] to [u,v], n ticks, labels (optional list), color"""
    ta = cx.R(L.get("at"), cx.t0 + 0.2)
    (x0, y0), (x1, y1) = _pts({"pts": [L["from"], L["to"]], "px": L.get("px")}, cx)
    n = L.get("n", 10)
    c = col(L.get("color", "accent"))
    ang = math.atan2(y1 - y0, x1 - x0) + math.pi / 2
    nx, ny = math.cos(ang), math.sin(ang)
    shown = int(prog(t, ta, L.get("dur", 1.0)) * (n + 1))
    if shown <= 0:
        return

    def dr(d, k, w):
        d.line([(x0 * k, y0 * k), (lerp(x0, x1, min(1, shown / (n + 1))) * k, lerp(y0, y1, min(1, shown / (n + 1))) * k)], fill=c + (255,), width=w)
        for j in range(min(shown, n + 1)):
            u = j / n
            x, y = lerp(x0, x1, u), lerp(y0, y1, u)
            ln = 34 if j % 5 == 0 else 18
            d.line([(x * k, y * k), ((x + nx * ln) * k, (y + ny * ln) * k)], fill=c + (255,), width=w)
    _glow_layer(img, dr, c, L.get("width", 4), 8)
    for j, lab in enumerate(L.get("labels", []) or []):
        if j < shown:
            u = j / max(1, len(L["labels"]) - 1)
            spr = K.glow(K.text(str(lab), "label", 30, c, track=2), 8, (0, 0, 0), 1.2)
            K.put(img, spr, lerp(x0, x1, u) + nx * 70, lerp(y0, y1, u) + ny * 70)


def layer_grid(img, L, t, cx):
    """glowing grid laid onto the ground in perspective.  quad: 4 image-fraction corners (TL,TR,BR,BL), n [cols,rows]"""
    ta = cx.R(L.get("at"), cx.t0 + 0.2)
    p = eio(prog(t, ta, L.get("dur", 1.2)))
    if p <= 0:
        return
    Q = _pts({"pts": L["quad"], "px": L.get("px")}, cx)
    nc, nr = L.get("n", [10, 10])
    c = col(L.get("color", "accent"))

    def bil(u, v):
        tl, tr, br, bl = Q
        top = (lerp(tl[0], tr[0], u), lerp(tl[1], tr[1], u))
        bot = (lerp(bl[0], br[0], u), lerp(bl[1], br[1], u))
        return lerp(top[0], bot[0], v), lerp(top[1], bot[1], v)

    def dr(d, k, w):
        for i in range(nc + 1):
            u = i / nc
            if u > p * 1.001:
                break
            a, b = bil(u, 0), bil(u, p)
            d.line([(a[0] * k, a[1] * k), (b[0] * k, b[1] * k)], fill=c + (230,), width=w)
        for j in range(nr + 1):
            v = j / nr
            if v > p * 1.001:
                break
            a, b = bil(0, v), bil(p, v)
            d.line([(a[0] * k, a[1] * k), (b[0] * k, b[1] * k)], fill=c + (230,), width=w)
    _glow_layer(img, dr, c, L.get("width", 3), 10, L.get("alpha", 0.9))


def layer_slash(img, L, t, cx):
    """red slash across an 'out' item: from/to points (image fractions); the area can be desaturated with shot desat"""
    ta = cx.R(L["at"])
    p = eo5(prog(t, ta, 0.22))
    if p <= 0:
        return
    (x0, y0), (x1, y1) = _pts({"pts": [L["from"], L["to"]], "px": L.get("px")}, cx)
    c = col(L.get("color", "loss"))
    _glow_layer(img, lambda d, k, w: d.line([(x0 * k, y0 * k), (lerp(x0, x1, p) * k, lerp(y0, y1, p) * k)], fill=c + (255,), width=w),
                c, L.get("width", 16), 12)
    if ta not in cx.hits:
        cx.hits.append(ta)


def layer_route(img, L, t, cx):
    """animated path (dashed by default) with an arrowhead: pts, color, dur, arc (bulge px for 2-point routes)"""
    ta = cx.R(L.get("at"), cx.t0 + 0.2)
    p = eio(prog(t, ta, L.get("dur", 1.0)))
    if p <= 0:
        return
    P = _pts(L, cx)
    if len(P) == 2 and L.get("arc", 0):
        (a, b), arc = P, L["arc"]
        P = [(lerp(a[0], b[0], u), lerp(a[1], b[1], u) - arc * math.sin(math.pi * u)) for u in np.linspace(0, 1, 40)]
    Q = _partial(P, p)
    c = col(L.get("color", "accent"))

    def dr(d, k, w):
        if L.get("dashed", True):
            _dashed(d, Q, k, w, c + (255,))
        else:
            d.line([(x * k, y * k) for x, y in Q], fill=c + (255,), width=w)
        if len(Q) >= 2:
            (xa, ya), (xb, yb) = Q[-2], Q[-1]
            ang = math.atan2(yb - ya, xb - xa)
            hd = [(xb + 28 * math.cos(ang + s * 2.6), yb + 28 * math.sin(ang + s * 2.6)) for s in (-1, 1)]
            d.polygon([(xb * k, yb * k)] + [(x * k, y * k) for x, y in hd], fill=c + (255,))
    _glow_layer(img, dr, c, L.get("width", 7), 12)


def layer_sweep(img, L, t, cx):
    """light sweep across the whole frame (shine on a key object): at, dur, angle"""
    ta = cx.R(L.get("at"), cx.t0 + 0.2)
    p = prog(t, ta, L.get("dur", 0.7))
    if p <= 0 or p >= 1:
        return
    a = K.to_arr(img)
    xx = np.linspace(0, 1, K.W)[None, :]
    yy = np.linspace(0, 1, K.H)[:, None]
    band = np.exp(-((xx - lerp(-0.3, 1.3, eio(p)) - 0.3 * (yy - 0.5)) / 0.07) ** 2)[..., None]
    lum = a.mean(2, keepdims=True)
    img.paste(K.to_img(np.clip(a + band * 0.35 * (0.3 + lum), 0, 1)))


def layer_marker(img, L, t, cx):
    """pulsing ring on a point in the image (point [u,v]) + optional label"""
    ta = cx.R(L.get("at"), cx.t0 + 0.2)
    if t < ta:
        return
    (x, y), = _pts({"pts": [L["at_pt"]], "px": L.get("px")}, cx)
    c = col(L.get("color", "accent"))
    d = ImageDraw.Draw(img)
    k = K.W / 1920
    for j in range(2):
        q = ((t - ta) * 0.9 + j * 0.5) % 1.0
        r = 16 + 70 * q
        d.ellipse([(x - r) * k, (y - r) * k, (x + r) * k, (y + r) * k], outline=c + (int(230 * (1 - q)),), width=max(1, int(4 * k)))
    d.ellipse([(x - 9) * k, (y - 9) * k, (x + 9) * k, (y + 9) * k], fill=c + (255,))
    if L.get("label"):
        spr = K.box(L["label"], "label", 34, c, 16, 6, 190, 4)
        K.put(img, spr, x, y - 70, 1, eo(prog(t, ta + 0.1, 0.3)))


def layer_typed(img, L, t, cx):
    """typewriter line in a dark box: text, x, y, size, rate (chars/s)"""
    ta = cx.R(L.get("at"), cx.t0 + 0.2)
    s = L["text"]
    n = int(clamp((t - ta) * L.get("rate", 28), 0, len(s)))
    if n <= 0:
        return
    full = K.text(s, L.get("font", "courier"), L.get("size", 40), col(L.get("color", "text")), track=2)
    bx = Image.new("RGBA", (full.width + 30, full.height), (0, 0, 0, 0))
    ImageDraw.Draw(bx).rounded_rectangle([0, 0, bx.width - 1, bx.height - 1], 10, fill=(0, 0, 0, 175))
    part = K.text(s[:n] + ("|" if n < len(s) and int(t * 4) % 2 else ""), L.get("font", "courier"), L.get("size", 40),
                  col(L.get("color", "text")), track=2)
    bx.alpha_composite(part, (15, 0))
    K.put(img, bx, L.get("x", 960), L.get("y", 900))


def layer_image(img, L, t, cx):
    """sprite image (cutout png / logo / photo card) popping in: img, x, y, h (px height), card (bool), label"""
    ta, tb = cx.R(L.get("at"), cx.t0 + 0.2), cx.R(L.get("until"), None)
    p = T._fade(t, ta, tb, 0.35)
    if p <= 0.01:
        return
    if L.get("card"):
        spr = K.card(L["img"], L.get("w", 420), int(L.get("w", 420) * 0.62), L.get("label", ""), L.get("tag", ""))
    else:
        spr = _sprite(L["img"], L.get("h", 600))
    K.put(img, spr, L.get("x", 960), L.get("y", 540) + 30 * (1 - eo(prog(t, ta, 0.35))), lerp(0.94, 1.0, eo(prog(t, ta, 0.35))), p,
          rot=L.get("rot", 0))


@lru_cache(None)
def _sprite(n, h):
    a = K.rgba(n)
    im = Image.fromarray((a * 255).astype(np.uint8), "RGBA")
    im = im.resize((int(im.width * h / im.height), h), Image.LANCZOS)
    return K.shadow(im, 20, (0, 16), 0.55)


# ================================================================== SHOTS
def shot_split(s, t, cx):
    """two images side by side (VS / before-after): left {img, label}, right {img, label}, at_right (anchor), divider"""
    e = cx.e(t)
    out = np.zeros((K.H, K.W, 3), np.float32)
    half = K.W // 2
    for side, key in ((0, "left"), (1, "right")):
        it = s[key]
        ta = cx.R(it.get("at"), cx.t0 + (0.45 if side else 0.0))
        p = eo5(prog(t, ta, 0.4))
        if p <= 0:
            continue
        a = K.cover(K.photo(it["img"]), lerp(1.08, 1.15, e), *it.get("focus", [0.5, 0.5]), half, K.H)
        off = int((1 - p) * half * (1 if side else -1))
        x0 = side * half + off
        xs, xe = max(0, x0), min(K.W, x0 + half)
        if xe > xs:
            out[:, xs:xe] = a[:, xs - x0:xe - x0]
    img = K.to_img(out)
    k = K.W / 1920
    ImageDraw.Draw(img).line([(half, 0), (half, K.H)], fill=col(s.get("divider", "accent")) + (255,), width=max(1, int(6 * k)))
    for side, key in ((0, "left"), (1, "right")):
        it = s[key]
        if it.get("label"):
            ta = cx.R(it.get("at"), cx.t0 + (0.45 if side else 0.0))
            spr = K.box(it["label"], "label", 52, col(it.get("color", "text")), 28, 12, 190, 5)
            K.put(img, spr, 480 + 960 * side, 130, 1, eo(prog(t, ta + 0.2, 0.3)))
    if s.get("vs", True):
        ta = cx.R(s.get("at_right"), cx.t0 + 0.6)
        if t > ta:
            pv = max(0.01, spring(t, ta))
            K.put(img, K.glow(K.text("VS", "number", 120, col("accent2")), 20, (0, 0, 0), 1.3), 960, 540, min(1, pv), min(1, pv))
    return K.to_arr(img)


def shot_quiet(s, t, cx):
    """near-black hold before a reveal, optional single line: text, img (very dim bg)"""
    a = K.blur(K.cover(K.photo(s["img"]), 1.1), 8) * 0.18 if s.get("img") is not None else np.full((K.H, K.W, 3), 0.02, np.float32)
    img = K.to_img(a)
    if s.get("text"):
        ta = cx.R(s.get("at"), cx.t0 + 0.3)
        spr = K.glow(K.text(s["text"], "small", s.get("size", 64), col("text"), track=3), 12, (0, 0, 0), 1)
        K.put(img, spr, 960, 540, 1, eo(prog(t, ta, 0.8)))
    return K.to_arr(img)


def shot_map(s, t, cx):
    """map/earth image with glowing trails between points (image fractions): img, trails [{from,to,at,arc,color}],
    pins [{at_pt,label,at}], zoom, focus"""
    out = T.shot_photo({**s, "grade": s.get("grade", "film")}, t, cx)
    img = K.to_img(out)
    for tr in s.get("trails", []):
        layer_route(img, {"pts": [tr["from"], tr["to"]], "arc": tr.get("arc", 150), "at": tr.get("at"),
                          "color": tr.get("color", "accent"), "dur": tr.get("dur", 1.0), "dashed": tr.get("dashed", True)}, t, cx)
    for pn in s.get("pins", []):
        layer_marker(img, pn, t, cx)
    return K.to_arr(img)


def shot_cutout(s, t, cx):
    """person/object cutout (png with alpha) over a background photo with parallax: img (bg), fg, fg_x, fg_h, side"""
    e = cx.e(t)
    bg = K.blur(K.cover(K.photo(s["img"]), lerp(1.08, 1.14, e), lerp(0.48, 0.52, e), 0.5), s.get("bg_blur", 3)) * s.get("bg_dim", 0.6)
    img = K.to_img(bg)
    spr = _sprite(s["fg"], s.get("fg_h", 900))
    x = s.get("fg_x", 1400 if s.get("side", "right") == "right" else 520)
    pin = eo5(prog(t, cx.t0, 0.5))
    K.put(img, spr, x + lerp(60, 0, pin) - 25 * e, 1080 + 40, lerp(1.0, 1.04, e), pin, anchor="b")
    return K.to_arr(img)


def shot_title(s, t, cx):
    """channel / chapter title card: title, sub, img (bg, optional), logo (img key, optional)"""
    if s.get("img") is not None:
        bg = K.blur(K.cover(K.photo(s["img"]), lerp(1.05, 1.1, cx.e(t))), 6) * 0.32
    else:
        g = np.linspace(-1, 1, K.W)[None, :] ** 2 + np.linspace(-1, 1, K.H)[:, None] ** 2
        bg = (np.exp(-g * 1.3)[..., None] * np.array(col("accent"), np.float32) / 255 * 0.16 + 0.015).astype(np.float32)
    img = K.to_img(bg)
    ta = cx.R(s.get("at"), cx.t0 + 0.15)
    y = 540
    if s.get("logo") is not None:
        p = eo(prog(t, cx.t0, 0.5))
        K.put(img, K.glow(_sprite(s["logo"], 220), 30, col("accent"), 0.5), 960, 330, lerp(0.8, 1.0, p), p)
        y = 600
    pl = max(0.01, spring(t, ta, 8, 14))
    spr = K.glow(K.text(s["title"], "caption", s.get("size", 140), col(s.get("color", "accent")), track=8), 26, (0, 0, 0), 1.3)
    K.put(img, spr, 960, y, min(1.0, 1700 / spr.width) * min(1, pl) * lerp(1.05, 1.0, eo(prog(t, ta, 1.4))), min(1, pl))
    if s.get("sub"):
        tb = cx.R(s.get("sub_at"), ta + 0.5)
        K.put(img, K.text(s["sub"], "small", 54, col("text"), track=6), 960, y + 130, 1, eo(prog(t, tb, 0.5)))
        pw = eo(prog(t, tb + 0.1, 0.6))
        d = ImageDraw.Draw(img)
        k = K.W / 1920
        d.line([((960 - 480 * pw) * k, (y + 180) * k), ((960 + 480 * pw) * k, (y + 180) * k)], fill=col("accent") + (200,), width=max(1, int(3 * k)))
    return K.to_arr(img)


def shot_endcard(s, t, cx):
    """end card: question line + subscribe, logo optional, bg img optional"""
    s2 = dict(s)
    s2.setdefault("title", s.get("question", "SO... WAS IT WORTH IT?"))
    s2.setdefault("sub", s.get("line", "Tell me in the comments"))
    a = shot_title(s2, t, cx)
    img = K.to_img(a)
    tb = cx.R(s.get("subscribe_at"), cx.t0 + 1.6)
    p = max(0.01, spring(t, tb, 9, 16))
    if t > tb:
        K.put(img, _button("SUBSCRIBE", col("accent2")), 960, 930, min(1, p), min(1, p))
    return K.to_arr(img)


@lru_cache(None)
def _button(s, c):
    tx = K.text(s, "label", 52, (18, 18, 20), track=6)
    im = Image.new("RGBA", (tx.width + 60, tx.height + 10), (0, 0, 0, 0))
    ImageDraw.Draw(im).rounded_rectangle([0, 0, im.width - 1, im.height - 1], 16, fill=tuple(c) + (255,))
    im.alpha_composite(tx, (30, 5))
    return K.shadow(im, 14, (0, 8), 0.5)


T.SHOTS.update(split=shot_split, quiet=shot_quiet, map=shot_map, cutout=shot_cutout, title=shot_title, endcard=shot_endcard)
T.LAYERS.update(outline=layer_outline, ticks=layer_ticks, grid=layer_grid, slash=layer_slash, route=layer_route,
                sweep=layer_sweep, marker=layer_marker, typed=layer_typed, image=layer_image)


# ================================================================== SIM-binding video effects (Dec 2026)
def _at_xy(L, cx, dx=960, dy=540):
    if "at_pt" in L:
        (x, y), = _pts({"pts": [L["at_pt"]], "px": L.get("px")}, cx)
        return x, y
    return L.get("x", dx), L.get("y", dy)


def layer_otp(img, L, t, cx):
    """SMS / OTP notification bubble that drops in and types its code.
    at_pt [u,v] (on the phone screen) or x/y px, code "482916", sender "VERIFY", line "Your code is", w (px, 560),
    at, done (anchor: green tick + 'VERIFIED'), until"""
    ta, tb = cx.R(L.get("at"), cx.t0 + 0.2), cx.R(L.get("until"), None)
    if t < ta:
        return
    x, y = _at_xy(L, cx)
    w = L.get("w", 560)
    k_in = min(1.0, spring(t, ta, 10, 16))
    fade = T._fade(t, ta, tb, 0.3) if tb else 1.0
    acc = col(L.get("color", "accent"))
    code = str(L.get("code", "482916"))
    n = int(clamp((t - ta - 0.35) * L.get("rate", 14), 0, len(code)))
    shown = " ".join(code[:n] + "\u2022" * (len(code) - n))
    top = K.text(L.get("sender", "VERIFY"), "small", 28, acc, track=4)
    ln = K.text(L.get("line", "Your verification code is"), "small", 30, col("text"))
    cd = K.text(shown, "number", 76, (255, 255, 255), track=6)
    h = 70 + ln.height + cd.height
    bub = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(bub)
    d.rounded_rectangle([0, 0, w - 1, h - 1], 34, fill=(14, 24, 28, 232), outline=acc + (200,), width=3)
    d.ellipse([28, 30, 52, 54], fill=acc + (255,))
    bub.alpha_composite(top, (62, 8))
    bub.alpha_composite(ln, (34, 46))
    bub.alpha_composite(cd, ((w - cd.width) // 2, 46 + ln.height - 14))
    td = cx.R(L.get("done"), None)
    if td is not None and t >= td:
        q = eo(prog(t, td, 0.3))
        dd = ImageDraw.Draw(bub)
        cxx, cyy, r = w - 56, 42, 22
        dd.ellipse([cxx - r, cyy - r, cxx + r, cyy + r], fill=(46, 204, 113, int(255 * q)))
        dd.line([(cxx - 10, cyy), (cxx - 2, cyy + 9), (cxx + 12, cyy - 9)], fill=(255, 255, 255, int(255 * q)), width=5)
        if ta not in cx.hits and L.get("shake_done"):
            cx.hits.append(td)
    spr = K.shadow(bub, 22, (0, 14), 0.6)
    K.put(img, spr, x, y - 60 * (1 - k_in), lerp(0.85, 1.0, k_in) * L.get("scale", 1.0), min(1, k_in) * fade)


def _sim_icon(c, cross_p, w=220):
    h = int(w * 1.32)
    cut = int(w * 0.28)
    im = Image.new("RGBA", (w + 20, h + 20), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    o = 10
    body = [(o, o), (o + w - cut, o), (o + w, o + cut), (o + w, o + h), (o, o + h)]
    d.polygon(body, fill=(16, 30, 34, 225))
    d.line(body + [body[0]], fill=c + (255,), width=7, joint="curve")
    gx0, gy0, gx1, gy1 = o + w * .22, o + h * .38, o + w * .78, o + h * .80
    d.rounded_rectangle([gx0, gy0, gx1, gy1], 14, fill=(214, 178, 92, 255))
    gw, gh = gx1 - gx0, gy1 - gy0
    for fx in (1 / 3, 2 / 3):
        d.line([(gx0 + gw * fx, gy0), (gx0 + gw * fx, gy1)], fill=(120, 92, 40, 255), width=4)
    for fy in (1 / 3, 2 / 3):
        d.line([(gx0, gy0 + gh * fy), (gx1, gy0 + gh * fy)], fill=(120, 92, 40, 255), width=4)
    if cross_p > 0:
        rc = col("loss")
        a0, a1 = (o - 6, o + h + 6), (o + w + 6, o - 6)
        d.line([a0, (lerp(a0[0], a1[0], cross_p), lerp(a0[1], a1[1], cross_p))], fill=rc + (255,), width=16)
    return K.shadow(im, 18, (0, 12), 0.6)


def layer_sim(img, L, t, cx):
    """SIM-card icon that springs in (optionally sliding out sideways like a tray: slide [dx,dy] px),
    then a red strike at `cross` + status label (`label`, `cross_label`).  at_pt or x/y, w, at, until"""
    ta, tb = cx.R(L.get("at"), cx.t0 + 0.2), cx.R(L.get("until"), None)
    if t < ta:
        return
    x, y = _at_xy(L, cx)
    k_in = min(1.0, spring(t, ta, 9, 15))
    sl = L.get("slide")
    if sl:
        e = eo(prog(t, ta, 0.55))
        x, y = x + sl[0] * e, y + sl[1] * e
    tc = cx.R(L.get("cross"), None)
    cp = eo(prog(t, tc, 0.22)) if tc is not None else 0
    if tc is not None and t >= tc and tc not in cx.hits:
        cx.hits.append(tc)
    fade = T._fade(t, ta, tb, 0.3) if tb else 1.0
    c = col(L.get("color", "accent"))
    spr = _sim_icon(c, cp, L.get("w", 220))
    K.put(img, spr, x, y, lerp(0.7, 1.0, k_in) * L.get("scale", 1.0), min(1, k_in) * fade, rot=L.get("rot", 0))
    lab = L.get("cross_label") if (tc is not None and t >= tc) else L.get("label")
    if lab:
        lc = col("loss") if (tc is not None and t >= tc) else c
        b = K.box(lab, "label", 40, lc, 18, 8, 200, 4)
        K.put(img, b, x, y + L.get("w", 220) * 0.85, 1, min(1, k_in) * fade)


T.LAYERS.update(otp=layer_otp, sim=layer_sim)
