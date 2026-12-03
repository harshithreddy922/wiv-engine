"""Install the images he sends, in order, as img/NN.png (cleaned).
  python3 prep_images.py VIDEO_OR_PART_DIR file1 file2 ... [--start 1]
      [--blur 3:0.7,0.8,0.95,0.95]   blur a box (image fractions x0,y0,x1,y1) in image NN (repeatable; logos, plates, faces)
      [--cutout 5]                    also write NN_cut.png (person/object with alpha, rembg isnet-general-use)
      [--page 2]                      page to take from PDFs (default 1)
Automatic: Gemini sparkle watermark removed (files named like Gemini_Generated_Image*), EXIF rotation applied,
HEIC/WebP/JPG/PDF converted, low-res / portrait warnings for full-frame use.  Never mirrors images."""
import argparse, os, subprocess, sys
import numpy as np
import cv2
from PIL import Image, ImageOps


def load_any(path, page=1):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        base = "/tmp/_pdfpage"
        subprocess.run(["pdftoppm", "-r", "200", "-f", str(page), "-l", str(page), "-png", path, base], check=True)
        cand = sorted(f for f in os.listdir("/tmp") if f.startswith("_pdfpage"))
        im = Image.open(os.path.join("/tmp", cand[-1])).convert("RGB")
        for f in cand:
            os.remove(os.path.join("/tmp", f))
        return im
    if ext in (".heic", ".heif"):
        try:
            from pillow_heif import register_heif_opener
            register_heif_opener()
        except ImportError:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--break-system-packages", "pillow-heif"])
            from pillow_heif import register_heif_opener
            register_heif_opener()
    im = Image.open(path)
    im = ImageOps.exif_transpose(im)
    return im.convert("RGBA") if im.mode in ("RGBA", "LA", "P") else im.convert("RGB")


def remove_sparkle(a):
    """Gemini star in the bottom-right corner: find the bright compact blob vs a median-filtered background, inpaint"""
    h, w = a.shape[:2]
    s = int(min(w, h) * 0.13)
    y0, x0 = h - s, w - s
    crop = a[y0:, x0:, :3]
    med = cv2.medianBlur(crop, 31)
    diff = np.abs(crop.astype(np.int16) - med.astype(np.int16)).sum(2)
    m = (diff > 45).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    if n <= 1:
        return a, False
    # pick the biggest blob that is not touching the image edge
    best = None
    for i in range(1, n):
        x, y, bw, bh, area = st[i]
        if area < 30 or x + bw >= s - 1 or y + bh >= s - 1 or bw > s * 0.7 or bh > s * 0.7:
            continue
        if best is None or area > st[best][4]:
            best = i
    if best is None:
        return a, False
    mask = np.zeros(a.shape[:2], np.uint8)
    mask[y0:, x0:] = (lab == best).astype(np.uint8) * 255
    mask = cv2.dilate(mask, np.ones((9, 9), np.uint8))
    out = a.copy()
    out[..., :3] = cv2.inpaint(np.ascontiguousarray(a[..., :3]), mask, 6, cv2.INPAINT_TELEA)
    return out, True


def blur_box(a, box):
    h, w = a.shape[:2]
    x0, y0, x1, y1 = [float(v) for v in box.split(",")]
    X0, Y0, X1, Y1 = int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)
    r = max(15, int(min(X1 - X0, Y1 - Y0) * 0.25)) | 1
    sub = cv2.GaussianBlur(a[Y0:Y1, X0:X1], (r, r), 0)
    sub = cv2.GaussianBlur(sub, (r, r), 0)
    a[Y0:Y1, X0:X1] = sub
    return a


def cutout(src_png, dst_png):
    try:
        from rembg import remove, new_session
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--break-system-packages", "rembg", "onnxruntime"])
        from rembg import remove, new_session
    im = Image.open(src_png).convert("RGB")
    out = remove(im, session=new_session("isnet-general-use"))
    a = np.array(out)
    al = a[..., 3].astype(np.float32)
    al = cv2.GaussianBlur(al, (0, 0), 1.2)                     # smooth edge
    al[al < 12] = 0
    a[..., 3] = np.clip(al, 0, 255).astype(np.uint8)
    ys, xs = np.where(a[..., 3] > 10)
    if len(xs):
        pad = 10
        a = a[max(0, ys.min() - pad):ys.max() + pad, max(0, xs.min() - pad):xs.max() + pad]
    Image.fromarray(a, "RGBA").save(dst_png)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("files", nargs="+")
    ap.add_argument("--start", type=int, default=None)
    ap.add_argument("--blur", action="append", default=[])
    ap.add_argument("--cutout", action="append", default=[])
    ap.add_argument("--page", type=int, default=1)
    a = ap.parse_args()
    img = os.path.join(os.path.abspath(a.dir), "img")
    os.makedirs(img, exist_ok=True)
    start = a.start
    if start is None:
        have = [int(f[:2]) for f in os.listdir(img) if f[:2].isdigit() and f.endswith(".png") and "_" not in f]
        start = max(have) + 1 if have else 1
    blurs = {}
    for b in a.blur:
        n, box = b.split(":")
        blurs.setdefault(int(n), []).append(box)
    cuts = {int(c) for c in a.cutout}
    for k, f in enumerate(a.files):
        n = start + k
        im = load_any(f, a.page)
        arr = np.array(im)
        notes = []
        if "gemini" in os.path.basename(f).lower():
            arr, ok = remove_sparkle(arr)
            notes.append("sparkle removed" if ok else "no sparkle found")
        for box in blurs.get(n, []):
            arr = blur_box(arr, box)
            notes.append(f"blurred {box}")
        dst = os.path.join(img, f"{n:02d}.png")
        Image.fromarray(arr).save(dst)
        h, w = arr.shape[:2]
        if w < 1280:
            notes.append(f"LOW-RES {w}px wide: ok for cards/docs, soft as a full-frame shot - ask for a bigger one")
        if h > w * 1.05:
            notes.append("PORTRAIT: use as doc/card/cutout or reframe; full-frame crops a lot")
        if n in cuts:
            cutout(dst, os.path.join(img, f"{n:02d}_cut.png"))
            notes.append(f"cutout -> {n:02d}_cut.png")
        print(f"{n:02d}.png  {w}x{h}  <- {os.path.basename(f)}" + ("   " + "; ".join(notes) if notes else ""))


if __name__ == "__main__":
    main()
