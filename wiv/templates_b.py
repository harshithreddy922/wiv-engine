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
    if callable(cx.view):
        return [cx.view(p[0], p[1]) for p in P]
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
        bg = K.blur(K.cover(K.photo(s["img"]), lerp(1.05, 1.1, cx.e(t))), 6) * s.get("bg_dim", 0.32)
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


# ================================================================== SIM-binding video: phone UI, waves, app grid, scan HUD
_PH_W, _PH_H = 500, 1020          # phone sprite size (layout px)
_AV = [(255, 138, 101), (100, 181, 246), (186, 104, 200), (255, 213, 79), (77, 208, 225), (129, 199, 132)]


def _ui(s, size, c, w=600):
    return K.text(s, "ui", size, c, weight=w)


def _status_bar(d, img, sw, nosim_p, c_ok):
    d.text((34, 22), "9:41", font=K.font("ui", 26, 700), fill=(240, 240, 240, 255))
    # wifi arcs
    x0, y0 = sw - 150, 40
    for i, r in enumerate((6, 13, 20)):
        d.arc([x0 - r, y0 - r, x0 + r, y0 + r], 225, 315, fill=(240, 240, 240, 255), width=4)
    # signal bars or NO SIM
    if nosim_p < 0.5:
        for i in range(4):
            h = 8 + i * 5
            d.rectangle([sw - 118 + i * 9, 44 - h, sw - 112 + i * 9, 44], fill=(240, 240, 240, 255))
    else:
        rc = col("loss")
        d.text((96, 25), "No SIM", font=K.font("ui", 20, 800), fill=rc + (255,))
    d.rounded_rectangle([sw - 78, 28, sw - 36, 48], 5, outline=(240, 240, 240, 255), width=3)
    d.rectangle([sw - 74, 32, sw - 46, 44], fill=(240, 240, 240, 255))


_NAMES = [("Mom", "Call me when free"), ("College gang", "Who's coming tonight?"), ("Office", "Meeting moved to 4"),
          ("Bank alerts", "A/c credited"), ("Priya", "Sent a photo"), ("Family", "Happy birthday!"), ("Landlord", "Rent reminder")]


def _screen(kind, sp, t, cx, st, sw, sh):
    """draw one screen state into an RGBA image (sw x sh)"""
    acc = col("accent")
    im = Image.new("RGBA", (sw, sh), (11, 20, 24, 255))
    d = ImageDraw.Draw(im)
    nos = st.get("nosim")
    nosim_p = eo(prog(t, cx.R(nos), 0.2)) if nos is not None else 0.0
    if kind in ("chats", "locked"):
        d.rectangle([0, 0, sw, 150], fill=(16, 30, 36, 255))
        d.text((34, 82), st.get("title", "Chats"), font=K.font("ui", 44, 800), fill=(245, 245, 245, 255))
        # wifi-connected / sim banner
        ta = cx.R(st.get("at"), cx.t0)
        rows = list(_NAMES)
        new_at = cx.R(st.get("new"), None)
        y = 170
        if st.get("wifi_banner") is not None:
            y += int(84 * eo(prog(t, cx.R(st["wifi_banner"]), 0.35)))
        if new_at is not None and t >= new_at:
            q = eo(prog(t, new_at, 0.35))
            rows = [(st.get("new_name", "Unknown +91"), st.get("new_msg", "New message"))] + rows
            y -= int(112 * (1 - q))
        for i, (nm, msg) in enumerate(rows):
            p = eo(prog(t, ta + 0.06 * i, 0.35))
            if p <= 0:
                continue
            xo = int(60 * (1 - p))
            a = int(255 * p)
            cxx, cyy = 70 + xo, y + 52
            d.ellipse([cxx - 36, cyy - 36, cxx + 36, cyy + 36], fill=_AV[i % len(_AV)] + (a,))
            d.text((cxx - 12, cyy - 20), nm[0], font=K.font("ui", 32, 800), fill=(20, 20, 20, a))
            d.text((126 + xo, y + 18), nm, font=K.font("ui", 30, 700), fill=(240, 240, 240, a))
            d.text((126 + xo, y + 58), msg, font=K.font("ui", 24, 500), fill=(160, 175, 180, a))
            if i == 0 and new_at is not None and t >= new_at:
                d.ellipse([sw - 70, y + 50, sw - 36, y + 84], fill=acc + (a,))
            d.line([(126, y + 108), (sw - 20, y + 108)], fill=(40, 55, 60, a), width=1)
            y += 112
        if st.get("wifi_banner") is not None:
            tb = cx.R(st["wifi_banner"])
            q = eo(prog(t, tb, 0.35))
            if q > 0:
                by = int(lerp(128, 158, q))
                a8 = int(255 * q)
                d.rounded_rectangle([24, by, sw - 24, by + 62], 18, fill=(acc[0] // 5, acc[1] // 4, acc[2] // 5, int(245 * q)), outline=acc + (a8,), width=3)
                d.text((50, by + 15), "Connected via Wi-Fi", font=K.font("ui", 27, 700), fill=acc + (a8,))
    if kind == "locked":
        lp = eo(prog(t, cx.R(st.get("at"), cx.t0), 0.45))
        ov = Image.new("RGBA", (sw, sh), (5, 8, 10, int(225 * lp)))
        im.alpha_composite(ov)
        d = ImageDraw.Draw(im)
        rc = col("loss")
        s = lerp(1.6, 1.0, eo5(prog(t, cx.R(st.get("at"), cx.t0), 0.35)))
        cx0, cy0 = sw // 2, int(sh * 0.40)
        bw, bh = int(150 * s), int(120 * s)
        a = int(255 * lp)
        d.arc([cx0 - int(52 * s), cy0 - bh // 2 - int(80 * s), cx0 + int(52 * s), cy0 - bh // 2 + int(30 * s)], 180, 360, fill=rc + (a,), width=max(4, int(18 * s)))
        d.rounded_rectangle([cx0 - bw // 2, cy0 - bh // 2, cx0 + bw // 2, cy0 + bh // 2], 18, fill=rc + (a,))
        d.ellipse([cx0 - 13, cy0 - 20, cx0 + 13, cy0 + 6], fill=(10, 10, 10, a))
        d.rectangle([cx0 - 5, cy0, cx0 + 5, cy0 + 30], fill=(10, 10, 10, a))
        for j, (ln, sz, c) in enumerate([(st.get("lock_title", "Account locked"), 40, (245, 245, 245)),
                                         (st.get("lock_line", "Registered SIM not found"), 26, (190, 190, 190))]):
            tx = _ui(ln, sz, c, 800 if j == 0 else 500)
            im.alpha_composite(Image.eval(tx, lambda v: v) if lp > 0.99 else tx, (max(0, (sw - tx.width) // 2), int(sh * 0.56) + j * 62 - 20))
        d = ImageDraw.Draw(im)
        d.rounded_rectangle([60, int(sh * 0.74), sw - 60, int(sh * 0.74) + 76], 38, outline=rc + (a,), width=4)
        bt = _ui("Insert registered SIM", 28, rc, 800)
        im.alpha_composite(bt, ((sw - bt.width) // 2, int(sh * 0.74) + 2))
    _status_bar(ImageDraw.Draw(im), im, sw, nosim_p, acc)
    return im


def _phone_sprite(screen, glow_c, glow_a):
    W_, H_ = _PH_W, _PH_H
    pad = 14
    ph = Image.new("RGBA", (W_, H_), (0, 0, 0, 0))
    d = ImageDraw.Draw(ph)
    d.rounded_rectangle([0, 0, W_ - 1, H_ - 1], 72, fill=(22, 24, 27, 255), outline=(120, 128, 132, 255), width=4)
    sw, sh = W_ - 2 * pad, H_ - 2 * pad
    m = Image.new("L", (sw, sh), 0)
    ImageDraw.Draw(m).rounded_rectangle([0, 0, sw - 1, sh - 1], 60, fill=255)
    ph.paste(screen, (pad, pad), m)
    d = ImageDraw.Draw(ph)
    d.rounded_rectangle([W_ // 2 - 70, pad + 12, W_ // 2 + 70, pad + 46], 17, fill=(5, 5, 6, 255))
    spr = K.shadow(ph, 30, (0, 26), 0.7)
    if glow_a > 0:
        spr = K.glow(spr, 40, glow_c, glow_a)
    return spr


def shot_phone(s, t, cx):
    """3D-ish phone with a live messaging screen over a blurred, parallaxing real photo.
    img (bg), x (phone centre, 1180), screens: [{at, kind: chats|locked, nosim (anchor), wifi_banner (anchor),
    new (anchor: unknown +91 chat pops in), new_name, new_msg, lock_title, lock_line}], tilt (deg), glow (accent|loss|none)"""
    e = cx.e(t)
    bg = K.blur(K.cover(K.photo(s["img"]), lerp(1.12, 1.2, e), lerp(0.47, 0.53, e), 0.5), s.get("bg_blur", 7)) * s.get("bg_dim", 0.62)
    img = K.to_img(bg)
    sw, sh = _PH_W - 28, _PH_H - 28
    scr = sorted(s.get("screens", [{"kind": "chats"}]), key=lambda q: cx.R(q.get("at"), cx.t0))
    cur, prev = scr[0], None
    for q in scr:
        if cx.R(q.get("at"), cx.t0) <= t:
            prev, cur = (cur if q is not cur else prev), q
    screen = _screen(cur.get("kind", "chats"), None, t, cx, cur, sw, sh)
    gc = s.get("glow", "accent")
    ga = 0.0 if gc == "none" else 0.35 + 0.15 * math.sin(t * 3)
    if cur.get("kind") == "locked":
        gc, ga = "loss", 0.5
    spr = _phone_sprite(screen, col(gc) if gc != "none" else (0, 0, 0), ga)
    pin = eo5(prog(t, cx.t0 - 0.05, 0.6))
    x = s.get("x", 1180) + 400 * (1 - pin)
    y = 560 + 8 * math.sin(t * 1.6) + 120 * (1 - pin)
    K.put(img, spr, x, y, lerp(0.86, 0.9, e) * s.get("scale", 1.0), pin, rot=s.get("tilt", -5) + 2 * (1 - pin))
    cx.view = None
    return K.to_arr(img)


def layer_waves(img, L, t, cx):
    """radio / Wi-Fi waves pulsing out of a point: at_pt or x/y, n (3), r (220), arc (deg span, 110; 360 = rings),
    dir (deg, -90 = up), color, at, until"""
    ta, tb = cx.R(L.get("at"), cx.t0 + 0.1), cx.R(L.get("until"), None)
    if t < ta or (tb is not None and t > tb + 0.3):
        return
    fade = T._fade(t, ta, tb, 0.3) if tb else 1.0
    x, y = _at_xy(L, cx)
    c = col(L.get("color", "accent"))
    span, dr, R = L.get("arc", 110), L.get("dir", -90), L.get("r", 220)
    k = K.W / 1920

    def draw(d, k_, w):
        for j in range(L.get("n", 3)):
            q = ((t - ta) * 0.8 + j / L.get("n", 3)) % 1.0
            r = 30 + R * q
            a = int(255 * (1 - q) * fade)
            box = [(x - r) * k_, (y - r) * k_, (x + r) * k_, (y + r) * k_]
            if span >= 360:
                d.ellipse(box, outline=c + (a,), width=w)
            else:
                d.arc(box, dr - span / 2, dr + span / 2, fill=c + (a,), width=w)
    _glow_layer(img, draw, c, L.get("width", 7), 12)


def _tile(name, c, lock_p, w=200):
    h = w + 56
    im = Image.new("RGBA", (w + 20, h + 20), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    g = tuple(int(lerp(v, m, lock_p)) for v, m in zip(c, (70, 74, 78)))
    d.rounded_rectangle([10, 10, 10 + w, 10 + w], 46, fill=g + (255,))
    ini = K.text(name[0], "ui", 110, (255, 255, 255), weight=800)
    im.alpha_composite(ini, (10 + (w - ini.width) // 2, 10 + (w - ini.height) // 2))
    lb = K.text(name, "ui", 30, col(K.THEME.get("board_ink", "#EBEBEB")), weight=700)
    im.alpha_composite(lb, (max(0, 10 + (w - lb.width) // 2), w + 2))
    if lock_p > 0:
        rc = col("loss")
        d = ImageDraw.Draw(im)
        cx0, cy0 = 10 + w - 30, 40
        s = lerp(1.8, 1.0, eo5(min(1, lock_p * 1.5)))
        a = int(255 * min(1, lock_p * 2))
        d.ellipse([cx0 - 36 * s, cy0 - 36 * s, cx0 + 36 * s, cy0 + 36 * s], fill=rc + (a,))
        d.arc([cx0 - 12 * s, cy0 - 26 * s, cx0 + 12 * s, cy0 + 2 * s], 180, 360, fill=(255, 255, 255, a), width=max(2, int(5 * s)))
        d.rounded_rectangle([cx0 - 17 * s, cy0 - 8 * s, cx0 + 17 * s, cy0 + 18 * s], 4, fill=(255, 255, 255, a))
    return K.shadow(im, 16, (0, 12), 0.6)


_APP_COL = [(37, 211, 102), (42, 171, 238), (58, 118, 240), (255, 214, 0), (240, 120, 60), (0, 170, 120), (90, 70, 220), (230, 60, 120)]


def layer_apps(img, L, t, cx):
    """grid of app tiles (generic coloured tiles with initials + names, no logos) that fly in, then lock one by one.
    apps: [{name, at}], cols (4), w (200), y (center), lock (anchor: locks start), lock_gap (0.12)"""
    apps = L["apps"]
    ncol, w = L.get("cols", 4), L.get("w", 190)
    gx, gy = w + 90, w + 110
    rows = math.ceil(len(apps) / ncol)
    x0 = 960 - (ncol - 1) * gx / 2
    y0 = L.get("y", 540) - (rows - 1) * gy / 2
    tl = cx.R(L.get("lock"), None)
    for i, a in enumerate(apps):
        ta = cx.R(a.get("at"), cx.t0 + 0.2 + 0.08 * i)
        if t < ta:
            continue
        p = min(1.0, spring(t, ta, 10, 15))
        lp = eo(prog(t, tl + i * L.get("lock_gap", 0.12), 0.3)) if tl is not None else 0
        if tl is not None and lp > 0 and (tl + i * L.get("lock_gap", 0.12)) not in cx.hits and i % 3 == 0:
            cx.hits.append(tl + i * L.get("lock_gap", 0.12))
        spr = _tile(a["name"], a.get("color") and col(a["color"]) or _APP_COL[i % len(_APP_COL)], lp, w)
        x, y = x0 + (i % ncol) * gx, y0 + (i // ncol) * gy
        K.put(img, spr, x, y + 80 * (1 - eo(prog(t, ta, 0.4))), lerp(0.6, 1.0, p), min(1, p * 1.5))


def layer_scan(img, L, t, cx):
    """investigation HUD on a real thing: corner brackets around a box (image fractions [x0,y0,x1,y1]), a scan line
    sweeping down, and typed readout lines next to it.  box, lines [..], at, side right|left, color"""
    ta = cx.R(L.get("at"), cx.t0 + 0.2)
    if t < ta:
        return
    (x0, y0), (x1, y1) = _pts({"pts": [L["box"][:2], L["box"][2:]], "px": L.get("px")}, cx)
    c = col(L.get("color", "accent"))
    p = eo(prog(t, ta, 0.45))
    k = K.W / 1920
    cl = 0.18 * min(x1 - x0, y1 - y0)
    mx, my = (x0 + x1) / 2, (y0 + y1) / 2
    X0, X1 = lerp(mx, x0, p), lerp(mx, x1, p)
    Y0, Y1 = lerp(my, y0, p), lerp(my, y1, p)

    def draw(d, k_, w):
        for (ax, ay, sx, sy) in ((X0, Y0, 1, 1), (X1, Y0, -1, 1), (X0, Y1, 1, -1), (X1, Y1, -1, -1)):
            d.line([(ax * k_, (ay + sy * cl) * k_), (ax * k_, ay * k_), ((ax + sx * cl) * k_, ay * k_)], fill=c + (255,), width=w)
        if p >= 1:
            q = ((t - ta - 0.45) / 1.4) % 1.0
            yy = lerp(Y0, Y1, q)
            d.line([(X0 * k_, yy * k_), (X1 * k_, yy * k_)], fill=c + (170,), width=max(1, w // 2))
    _glow_layer(img, draw, c, 6, 10)
    lines = L.get("lines", [])
    side = L.get("side", "right")
    tx_x = (X1 + 40) if side == "right" else (X0 - 40)
    for j, ln in enumerate(lines):
        tj = ta + 0.5 + 0.45 * j
        n = int(clamp((t - tj) * 30, 0, len(ln)))
        if n <= 0:
            continue
        spr = K.text(ln[:n], "small", 30, c if j == 0 else col("text"), track=2)
        bx = Image.new("RGBA", (spr.width + 24, spr.height - 8), (0, 0, 0, 170))
        bx.alpha_composite(spr, (12, -4))
        K.put(img, bx, tx_x, Y0 + 30 + 58 * j, 1, 1, anchor="l" if side == "right" else "r")


T.SHOTS.update(phone=shot_phone)
T.LAYERS.update(waves=layer_waves, apps=layer_apps, scan=layer_scan)


# ================================================================== clean caption style (theme cap_style: clean)
# Heavy geometric sans (reference: small white line above a big yellow keyword), no bands, no boxes.
# A soft black shadow is added ONLY when the background under the text would hurt legibility.
def _lum(rgb):
    a = np.asarray(rgb, np.float32) / 255.0
    a = np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)
    return 0.2126 * a[..., 0] + 0.7152 * a[..., 1] + 0.0722 * a[..., 2]


def shade_need(img, x, y, w, h, fg):
    """0..1: how much a shadow is needed for text of colour fg in the layout box centred at x,y (w x h)"""
    k = K.W / 1920
    X0, Y0 = int(max(0, (x - w / 2) * k)), int(max(0, (y - h / 2) * k))
    X1, Y1 = int(min(img.width, (x + w / 2) * k)), int(min(img.height, (y + h / 2) * k))
    if X1 - X0 < 4 or Y1 - Y0 < 4:
        return 0.0
    reg = np.asarray(img.crop((X0, Y0, X1, Y1)).convert("RGB").resize((64, 24)))
    lb = _lum(reg)
    lf = float(_lum(np.array(fg[:3], np.float32)[None, :])[0])
    hi, lo = np.maximum(lb, lf), np.minimum(lb, lf)
    cr = (hi + 0.05) / (lo + 0.05)                     # per-pixel contrast ratio
    bad = float(np.mean(cr < 4.0))                    # share of pixels with weak contrast
    busy = float(np.std(lb))
    if lf < 0.2:                                      # dark text: only shade if the background is dark too
        return float(np.clip(bad * 1.6 - 0.4, 0, 1))
    return float(np.clip(bad * 1.6 + max(0.0, busy - 0.12) * 3, 0, 1))


def put_text(img, spr, x, y, sc=1.0, a=1.0, fg=(255, 255, 255), anchor="c", force=None):
    """place a text sprite; add a soft black shadow only if the background needs it"""
    need = force if force is not None else shade_need(img, x, y, spr.width * sc, spr.height * sc, fg)
    if need > 0.08:
        spr = K.shadow(spr, int(10 + 10 * need), (0, int(3 + 4 * need)), 0.45 + 0.45 * need)
        spr = K.glow(spr, 16, (0, 0, 0), 0.35 + 0.6 * need) if need > 0.5 else spr
    K.put(img, spr, x, y, sc, a, anchor=anchor)


def vgrad(spr, top=1.12, bot=0.84):
    """vertical light-to-dark gradient on a text sprite (reference-style yellow)"""
    a = np.asarray(spr).astype(np.float32)
    g = np.linspace(top, bot, a.shape[0])[:, None, None]
    a[..., :3] = np.clip(a[..., :3] * g, 0, 255)
    return Image.fromarray(a.astype(np.uint8), "RGBA")


def ctext(s, role, size, c, grad=True):
    tr = K.THEME.get("cap_track", 0)
    spr = K.text(s, role, size, c, track=tr)
    bb = spr.getchannel("A").getbbox()
    if bb:                       # tight crop: the sprite box == the visible letters (keeps highlight bars aligned)
        spr = spr.crop((max(0, bb[0] - 2), max(0, bb[1] - 2), bb[2] + 2, bb[3] + 2))
    return vgrad(spr) if grad and K.THEME.get("cap_grad", True) else spr


def _clean(L):
    return K.THEME.get("cap_style") == "clean" and not L.get("classic")


_cap_old, _pop_old, _cnt_old = T.LAYERS["caption"], T.LAYERS["pop"], T.LAYERS["counter"]


def layer_caption_clean(img, L, t, cx):
    """small UPPERCASE white line (bold) above a BIG heavy keyword (accent2/yellow by default)"""
    if not _clean(L):
        return _cap_old(img, L, t, cx)
    ta, tb = cx.R(L.get("at"), cx.t0 + 0.15), cx.R(L.get("until"), cx.t1 - 0.05)
    p = T._fade(t, ta, tb, 0.25, 0.2)
    if p <= 0.01:
        return
    hl = L.get("hl")
    acc = col(L.get("color", "ink" if hl else "key"))
    size = L.get("size", 128)
    bs = ctext(L["big"], "caption", size, acc, grad=not hl)
    sc = min(1.0, 1600 / bs.width)
    tl = L.get("pos") == "top-left"
    x = 110 + bs.width * sc / 2 if tl else L.get("x", 960)
    y = L.get("y", 240 if tl else 800)
    pb = eo5(prog(t, ta + 0.06, 0.4))
    if L.get("small"):
        scol = col(L.get("small_color", "ink" if hl else "text"))
        ss = ctext(L["small"].upper(), "small", L.get("small_size", int(size * 0.5)), scol, grad=False)
        ssc = min(1.0, 1600 / ss.width)
        xs = 110 + ss.width * ssc / 2 if tl else x
        gap = L.get("gap", size * 0.45 if hl else size * 0.28)
        put_text(img, ss, xs, y + 4 - bs.height * sc / 2 - gap - ss.height * ssc / 2 + 14 * (1 - p), ssc, p, scol)
    if hl:
        _hl_bar(img, x, y + 4, bs.width * sc, bs.height * sc, eo(prog(t, ta, 0.45)) * p, col(hl if isinstance(hl, str) else "key"))
    put_text(img, bs, x, y + 30 * (1 - pb) + 4, sc * lerp(1.04, 1.0, pb), min(p, pb), acc)


def _hl_bar(img, x, y, w, h, p, c):
    """highlighter swipe behind a word (left to right)"""
    if p <= 0.01:
        return
    k = K.W / 1920
    px, py = max(18, h * 0.22), max(10, h * 0.16)
    x0, x1 = x - w / 2 - px, x + w / 2 + px
    y0, y1 = y - h / 2 - py, y + h / 2 + py
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([x0 * k, y0 * k, (x0 + (x1 - x0) * p) * k, y1 * k], int(10 * k), fill=c + (255,))


def layer_pop_clean(img, L, t, cx):
    """keyword that springs in, plain heavy text (no box)"""
    if not _clean(L) or L.get("box"):
        return _pop_old(img, L, t, cx)
    ta, tb = cx.R(L["at"]), cx.R(L.get("until"), None)
    if t < ta:
        return
    p = max(0.01, spring(t, ta)) * (T._fade(t, ta, tb) if tb else 1)
    c = col(L.get("color", "key"))
    spr = ctext(L["text"], "caption", L.get("size", 110), c)
    put_text(img, spr, L.get("x", 960), L.get("y", 540), min(1, p) * min(1.0, 1700 / spr.width), min(1, p), c)
    if L.get("shake", True) and ta not in cx.hits:
        cx.hits.append(ta)


def layer_counter_clean(img, L, t, cx):
    if not _clean(L):
        return _cnt_old(img, L, t, cx)
    v = L["value"]
    v0, v1 = (v if isinstance(v, (list, tuple)) else (0, v))
    ta = cx.R(L.get("at"), cx.t0 + 0.2)
    tb = cx.R(L.get("count_until"), ta + 1.2)
    te = cx.R(L.get("until"), None)
    if t < ta:
        return
    d = L.get("decimals", 0)
    val = K.roll(t, ta, tb, v0, v1, d)
    num = K.inr(val, d) if L.get("grouping", "indian") == "indian" else (f"{val:,.{d}f}" if d else f"{val:,}")
    p = max(0.01, spring(t, ta)) * (T._fade(t, ta, te) if te else 1)
    hl = L.get("hl")
    c = col(L.get("color", "ink" if hl else "key"))
    spr = ctext(f"{L.get('prefix', '')}{num}{L.get('suffix', '')}", "caption", L.get("size", 150), c, grad=not hl)
    x, y = L.get("x", 960), L.get("y", 800)
    if hl:
        _hl_bar(img, x, y + 18, spr.width * min(1.0, 1600 / spr.width), spr.height * min(1.0, 1600 / spr.width), eo(prog(t, ta, 0.4)), col(hl if isinstance(hl, str) else "key"))
    put_text(img, spr, x, y + 18, min(1, p) * min(1.0, 1600 / spr.width), min(1, p), c)
    if L.get("label"):
        lcol = col(L.get("label_color", "ink" if hl else "text"))
        lab = ctext(L["label"].upper(), "small", int(L.get("size", 150) * L.get("label_scale", 0.3)), lcol, grad=False)
        put_text(img, lab, x, y + 18 - spr.height / 2 - lab.height / 2 - L.get("size", 150) * (0.38 if hl else 0.25), 1, eo(prog(t, ta - 0.1, 0.35)) * (T._fade(t, ta - 0.1, te) if te else 1), lcol)


T.LAYERS.update(caption=layer_caption_clean, pop=layer_pop_clean, counter=layer_counter_clean)


# ================================================================== BOARD layout (explainer style: designed background + photo card + side column)
_BG = {}


def _board_bg(t):
    """dark slate board with a fine dot grid and two slowly drifting colour glows (theme accent / key)"""
    W_, H_ = K.W, K.H
    if "base" not in _BG or _BG["base"].shape[:2] != (H_, W_):
        base = np.zeros((H_, W_, 3), np.float32)
        top, bot = np.array(col(K.THEME.get("board_top", "#17243A")), np.float32) / 255, np.array(col(K.THEME.get("board_bot", "#0C1322")), np.float32) / 255
        g = np.linspace(0, 1, H_)[:, None, None]
        base[:] = top * (1 - g) + bot * g
        step = int(40 * W_ / 1920)
        dots = np.zeros((H_, W_), np.float32)
        dots[step // 2::step, step // 2::step] = 1
        dots = cv2.GaussianBlur(dots, (0, 0), 0.8) * 2.2
        light = float(np.mean(top)) > 0.5
        base += dots[..., None] * (-0.10 if light else 0.16)
        yy, xx = np.mgrid[0:H_, 0:W_].astype(np.float32)
        _BG["base"], _BG["xx"], _BG["yy"] = base, xx / W_, yy / H_
    out = _BG["base"].copy()
    xx, yy = _BG["xx"], _BG["yy"]
    for (cx_, cy_, r, c, amp, ph) in ((0.18, 0.25, 0.5, "accent", 0.16, 0.0), (0.85, 0.8, 0.55, "key", 0.12, 2.0)):
        x0 = cx_ + 0.05 * math.sin(t * 0.25 + ph)
        y0 = cy_ + 0.04 * math.cos(t * 0.21 + ph)
        d = ((xx - x0) ** 2 + ((yy - y0) * 0.56) ** 2) / r ** 2
        tint = np.array(col(c), np.float32) / 255
        if float(np.mean(out[0, 0])) > 0.5:      # light board: tint towards the colour instead of adding light
            out = out * (1 - np.exp(-d * 3)[..., None] * amp * 0.6) + np.exp(-d * 3)[..., None] * amp * 0.6 * tint
        else:
            out += np.exp(-d * 3)[..., None] * tint * amp
    return np.clip(out, 0, 1)


def _card_img(n, cw, ch, z, fx, fy, kind):
    a = K.photo(n, kind)
    ih, iw = a.shape[:2]
    s = max(cw / iw, ch / ih) * z
    vw, vh = cw / s, ch / s
    x0 = min(max(fx * iw - vw / 2, 0), iw - vw)
    y0 = min(max(fy * ih - vh / 2, 0), ih - vh)
    crop = a[int(y0):int(y0 + vh), int(x0):int(x0 + vw)]
    im = cv2.resize(crop, (max(1, int(cw)), max(1, int(ch))), interpolation=cv2.INTER_AREA)
    return im, (x0 / iw, y0 / ih, vw / iw, vh / ih)


def shot_board(s, t, cx):
    """explainer board: animated slate background + a real photo as a rounded card that slides in + optional kicker.
    img, side left|right|center, w (card width px, 1000), h (auto from image, max 860), x/y (card centre override),
    zoom [a,b], focus [x,y], kicker, kicker_color, grade, tilt.
    Layers draw on top; image-fraction points (outline, scan, marker, waves at_pt...) map onto the card."""
    k = K.W / 1920
    bg = _board_bg_dispatch(t)
    img = K.to_img(bg)
    e = cx.e(t)
    if s.get("img") is not None:
        a0 = K.photo(s["img"], s.get("grade", "film"))
        ih, iw = a0.shape[:2]
        side = s.get("side", "left")
        cw = s.get("w", 1000)
        ch = min(s.get("h", cw * ih / iw), 860)
        if ch == 860:
            cw = min(cw, s.get("w", 1000))
        X = s.get("x", {"left": 640, "right": 1280, "center": 960}[side])
        Y = s.get("y", 560)
        z0, z1 = s.get("zoom", [1.0, 1.08])
        fx, fy = s.get("focus", [0.5, 0.5])
        Z = lerp(z0, z1, e)
        pin = eo5(prog(t, cx.t0 + s.get("delay", 0.0), 0.65))
        dx = {"left": -1, "right": 1, "center": 0}[side] * 1100 * (1 - pin)
        dy = 300 * (1 - pin) if side == "center" else 0
        im, (u0, v0, uw, vh) = _card_img(s["img"], cw * k, ch * k, Z, fx, fy, s.get("grade", "film"))
        pil = Image.fromarray((np.clip(im, 0, 1) * 255).astype(np.uint8)).convert("RGBA")
        r = int(26 * k)
        m = Image.new("L", pil.size, 0)
        ImageDraw.Draw(m).rounded_rectangle([0, 0, pil.width - 1, pil.height - 1], r, fill=255)
        bw = int(6 * k)
        card = Image.new("RGBA", (pil.width + 2 * bw, pil.height + 2 * bw), (0, 0, 0, 0))
        ImageDraw.Draw(card).rounded_rectangle([0, 0, card.width - 1, card.height - 1], r + bw, fill=(255, 255, 255, 235))
        card.paste(pil, (bw, bw), m)
        card = K.shadow(card, int(28 * k), (0, int(22 * k)), 0.65)
        rot = s.get("tilt", 0) + (2.5 if side == "left" else -2.5) * (1 - pin)
        # K.put works in layout units; card sprite is already in pixel units -> scale 1/k
        K.put(img, card, X + dx, Y + dy, 1 / k if k != 1 else 1.0, min(1, pin * 1.6), rot=rot)
        L0, T0 = X + dx - cw / 2, Y + dy - ch / 2
        cx.view = lambda u, v: (L0 + (u - u0) / uw * cw, T0 + (v - v0) / vh * ch)
        cx.card = (X, Y, cw, ch)
    else:
        cx.view = None
    if s.get("kicker"):
        q = eo(prog(t, cx.t0 + 0.15, 0.4))
        c = col(s.get("kicker_color", "accent"))
        tx = K.text(s["kicker"].upper(), "label", 40, col(K.THEME.get("board_ink", "#FFFFFF")), track=3)
        bar = Image.new("RGBA", (tx.width - 4, tx.height - 22), (0, 0, 0, 0))
        d = ImageDraw.Draw(bar)
        d.rounded_rectangle([0, 6, 9, bar.height - 6], 4, fill=c + (255,))
        bar.alpha_composite(tx, (6, -11))
        K.put(img, bar, 90 + 30 * (1 - q), 84, 1, q, anchor="l")
        if K.THEME.get("board_style") == "tech":
            dl = ImageDraw.Draw(img)
            x0 = (90 + bar.width + 24) * k
            x1 = x0 + (1830 * k - x0) * eo(prog(t, cx.t0 + 0.25, 0.6))
            dl.line([(x0, 84 * k), (x1, 84 * k)], fill=col(K.THEME.get("board_ink", "#14202E")) + (60,), width=max(1, int(2 * k)))
    return K.to_arr(img)


def layer_pill(img, L, t, cx):
    """coloured rounded label that springs in.  text, x, y, size (52), color (bg), fg (text colour), at, until"""
    ta, tb = cx.R(L.get("at"), cx.t0 + 0.2), cx.R(L.get("until"), None)
    if t < ta:
        return
    p = max(0.01, spring(t, ta, 10, 15)) * (T._fade(t, ta, tb) if tb else 1)
    c = col(L.get("color", "accent"))
    fg = col(L.get("fg", "#0B0F14"))
    tx = K.text(L["text"], "caption", L.get("size", 52), fg, track=1)
    px, py = int(L.get("size", 52) * 0.5), int(L.get("size", 52) * 0.18)
    w, h = tx.width - 40 + 2 * px, tx.height - 40 + 2 * py
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(im).rounded_rectangle([0, 0, w - 1, h - 1], h // 2, fill=c + (255,))
    im.alpha_composite(tx, (px - 20, py - 20))
    K.put(img, K.shadow(im, 14, (0, 8), 0.45), L.get("x", 960), L.get("y", 540), min(1.05, p), min(1, p * 1.4),
          rot=L.get("rot", 0), anchor=L.get("anchor", "c"))
    if L.get("shake") and ta not in cx.hits:
        cx.hits.append(ta)


def layer_label(img, L, t, cx):
    """white text on a semi-transparent black box with a coloured bar, slides up.  text, x, y, size (40), bar, at, until"""
    ta, tb = cx.R(L.get("at"), cx.t0 + 0.2), cx.R(L.get("until"), None)
    p = T._fade(t, ta - 0.05, tb, 0.35)
    if p <= 0.01:
        return
    spr = K.box(L["text"].upper(), "label", L.get("size", 40), col(L.get("fg", "white")), 26, 12, 190, 3, col(L.get("bar", "accent")))
    K.put(img, spr, L.get("x", 960), L.get("y", 540) + 24 * (1 - p), 1, p, anchor=L.get("anchor", "c"))


T.SHOTS.update(board=shot_board)
T.LAYERS.update(pill=layer_pill, label=layer_label)


# ================================================================== richer board background (theme board_style: tech)
def _tech_layers():
    """static pieces, built once: circuit traces, ghost SIM chip, bokeh, vignette"""
    W_, H_ = K.W, K.H
    k = W_ / 1920
    PW, PH = int(W_ * 1.12), int(H_ * 1.12)
    rng = np.random.default_rng(7)
    # circuit traces: orthogonal polylines with round pads
    tr = Image.new("L", (PW, PH), 0)
    d = ImageDraw.Draw(tr)
    for _ in range(46):
        x, y = rng.integers(0, PW), rng.integers(0, PH)
        pts = [(x, y)]
        for _ in range(rng.integers(2, 5)):
            if rng.random() < 0.5:
                x += int(rng.choice([-1, 1]) * rng.integers(60, 260) * k)
            else:
                y += int(rng.choice([-1, 1]) * rng.integers(40, 200) * k)
            pts.append((x, y))
        d.line(pts, fill=255, width=max(1, int(2 * k)), joint="curve")
        for px, py in (pts[0], pts[-1]):
            r = int(5 * k)
            d.ellipse([px - r, py - r, px + r, py + r], outline=255, width=max(1, int(2 * k)))
    traces = np.asarray(tr).astype(np.float32) / 255
    # ghost SIM chip watermark (bottom-right, big)
    gs = Image.new("L", (W_, H_), 0)
    g = ImageDraw.Draw(gs)
    cw, ch = int(520 * k), int(680 * k)
    x0, y0 = int(W_ - 430 * k), int(H_ - 520 * k)
    cut = int(150 * k)
    body = [(x0, y0), (x0 + cw - cut, y0), (x0 + cw, y0 + cut), (x0 + cw, y0 + ch), (x0, y0 + ch)]
    g.line(body + [body[0]], fill=255, width=max(2, int(6 * k)), joint="curve")
    gx0, gy0, gx1, gy1 = x0 + cw * .22, y0 + ch * .36, x0 + cw * .78, y0 + ch * .78
    g.rounded_rectangle([gx0, gy0, gx1, gy1], int(26 * k), outline=255, width=max(2, int(6 * k)))
    for f in (1 / 3, 2 / 3):
        g.line([(gx0 + (gx1 - gx0) * f, gy0), (gx0 + (gx1 - gx0) * f, gy1)], fill=255, width=max(2, int(5 * k)))
        g.line([(gx0, gy0 + (gy1 - gy0) * f), (gx1, gy0 + (gy1 - gy0) * f)], fill=255, width=max(2, int(5 * k)))
    ghost = cv2.GaussianBlur(np.asarray(gs).astype(np.float32) / 255, (0, 0), 1.2 * k)
    # bokeh discs
    bk = []
    for _ in range(9):
        bk.append((rng.random(), rng.random(), (40 + rng.random() * 110) * k, rng.random() * 6.28, rng.choice(["accent", "key"])))
    yy, xx = np.mgrid[0:H_, 0:W_].astype(np.float32)
    v = ((xx / W_ - 0.5) ** 2 + ((yy / H_ - 0.5) * 0.9) ** 2)
    vig = np.clip(1 - v * 0.55, 0, 1)[..., None]
    return dict(traces=traces, ghost=ghost, bk=bk, vig=vig, xx=xx, yy=yy)


def _board_bg_tech(t):
    if "tech" not in _BG or _BG["tech"]["vig"].shape[:2] != (K.H, K.W):
        _BG["tech"] = _tech_layers()
    L = _BG["tech"]
    out = _board_bg(t)                       # gradient + dots + colour glows
    ink = np.array(col(K.THEME.get("board_ink", "#14202E")), np.float32) / 255
    acc = np.array(col("accent"), np.float32) / 255
    W_, H_ = K.W, K.H
    # drifting circuit traces (slow parallax), faint ink with an accent pulse travelling along
    ox = int((0.05 + 0.03 * math.sin(t * 0.12)) * W_)
    oy = int((0.05 + 0.03 * math.cos(t * 0.1)) * H_)
    tr = L["traces"][oy:oy + H_, ox:ox + W_]
    pulse = 0.5 + 0.5 * np.sin((L["xx"] + L["yy"]) / W_ * 9 - t * 2.2)
    a_tr = tr * (0.12 + 0.22 * pulse ** 6)
    tint = ink * (1 - pulse[..., None] ** 6) + acc * pulse[..., None] ** 6
    out = out * (1 - a_tr[..., None]) + tint * a_tr[..., None]
    # ghost SIM watermark
    gh = L["ghost"] * 0.10
    out = out * (1 - gh[..., None]) + ink * gh[..., None]
    # soft bokeh discs drifting upward
    for (u, v, r, ph, c) in L["bk"][:0]:
        cx_ = (u + 0.02 * math.sin(t * 0.3 + ph)) * W_
        cy_ = ((v - t * 0.012) % 1.0) * H_
        dd = ((L["xx"] - cx_) ** 2 + (L["yy"] - cy_) ** 2) / r ** 2
        m = np.clip(1.2 - dd, 0, 1) ** 1.5 * 0.08
        cc = np.array(col(c), np.float32) / 255
        out = out * (1 - m[..., None]) + cc * m[..., None]
    # diagonal light sweep, very soft
    sweep = np.exp(-(((L["xx"] / W_) - (L["yy"] / H_) * 0.6 - ((t * 0.07) % 1.6 - 0.3)) / 0.18) ** 2) * 0.06
    out = out + sweep[..., None]
    return np.clip(out * L["vig"], 0, 1)


_orig_board_bg = _board_bg


def _board_bg_dispatch(t):
    return _board_bg_tech(t) if K.THEME.get("board_style") == "tech" else _orig_board_bg(t)
