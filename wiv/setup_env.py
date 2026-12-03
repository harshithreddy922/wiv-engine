"""One-time setup per session: python deps, espeak-ng (OOV phones), core Google Fonts (theme fonts download on demand).
python3 setup_env.py [--rembg]"""
import os, subprocess, sys, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__))
FD = os.path.join(HERE, "fonts")
FONTS = {
    "Anton.ttf": "ofl/anton/Anton-Regular.ttf", "Bebas.ttf": "ofl/bebasneue/BebasNeue-Regular.ttf",
    "Oswald.ttf": "ofl/oswald/Oswald%5Bwght%5D.ttf", "Inter.ttf": "ofl/inter/Inter%5Bopsz,wght%5D.ttf",
    "Playfair.ttf": "ofl/playfairdisplay/PlayfairDisplay%5Bwght%5D.ttf",
    "CourierPrime-Bold.ttf": "ofl/courierprime/CourierPrime-Bold.ttf",
    "SpecialElite.ttf": "apache/specialelite/SpecialElite-Regular.ttf",
    "Barlow-Black.ttf": "ofl/barlowcondensed/BarlowCondensed-Black.ttf",
    "Barlow-SemiBold.ttf": "ofl/barlowcondensed/BarlowCondensed-SemiBold.ttf",
    "Cinzel.ttf": "ofl/cinzel/Cinzel%5Bwght%5D.ttf",
    "Cormorant.ttf": "ofl/cormorantgaramond/CormorantGaramond%5Bwght%5D.ttf",
}


def sh(c):
    return subprocess.run(c, shell=True, capture_output=True, text=True)


def main():
    pk = "pocketsphinx soundfile num2words pyyaml opencv-python-headless pillow scipy numpy fonttools"
    if "--rembg" in sys.argv:
        pk += " rembg onnxruntime"
    r = sh(f"pip install -q --break-system-packages {pk}")
    print("pip:", "ok" if r.returncode == 0 else r.stderr[-400:])
    if sh("which espeak-ng").returncode:
        sh("apt-get install -y -q espeak-ng || (apt-get update -q && apt-get install -y -q espeak-ng)")
    print("espeak-ng:", "ok" if sh("which espeak-ng").returncode == 0 else "missing (OOV words need manual phones)")
    os.makedirs(FD, exist_ok=True)
    for name, path in FONTS.items():
        dst = os.path.join(FD, name)
        if os.path.exists(dst) and os.path.getsize(dst) > 10000:
            continue
        try:
            urllib.request.urlretrieve("https://raw.githubusercontent.com/google/fonts/main/" + path, dst)
        except Exception as e:
            print("font failed", name, e)
    print("fonts:", len(os.listdir(FD)))
    print("ffmpeg:", "ok" if sh("which ffmpeg").returncode == 0 else "MISSING")


if __name__ == "__main__":
    main()
