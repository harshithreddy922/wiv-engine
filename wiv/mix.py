"""Mix voice + music bed + sfx for a part.
  python3 mix.py PART_DIR               -> out/mix.wav (-14 LUFS, TP -1.5) + per-section voice-over-music report
  python3 mix.py PART_DIR --audio       also out/audio_preview.mp3 (send this for approval before the full render)
  python3 mix.py PART_DIR --upload 30   after render.py --final: out/upload.mp4 under 30 MB (2-pass x264)
Music is sidechain-ducked under the voice and auto-levelled so that, while he speaks, it sits `gap` dB under the voice
in every section (default 11.5, accepted range 10-13; part.yaml `mix: {gap: 11.5, fx_offset: 6}`)."""
import argparse, json, os, subprocess, sys
import numpy as np
import soundfile as sf
import yaml

SR = 48000


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stderr[-1500:])
    return r.stderr


def graph(D, bedg, fxg):
    return (f"[0:a]aresample={SR},pan=stereo|c0=c0|c1=c0,apad=whole_dur={D},atrim=0:{D},asplit=3[v][key][key2];"
            f"[1:a]aresample={SR},lowshelf=f=120:g=-2,equalizer=f=2500:t=q:w=1.0:g=-4,volume={bedg}dB[b];"
            f"[b][key]sidechaincompress=threshold=0.03:ratio=3:attack=20:release=400:makeup=1[bd];"
            f"[2:a]aresample={SR},equalizer=f=2500:t=q:w=1.0:g=-3,volume={fxg}dB[f];"
            f"[f][key2]sidechaincompress=threshold=0.05:ratio=1.6:attack=8:release=250:makeup=1[fd]")


def probe(p):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", p], capture_output=True, text=True)
    return float(r.stdout.strip() or 0)


def rms_db(x):
    return 20 * np.log10(np.sqrt((x ** 2).mean()) + 1e-9)


def measure(out, D, voice, bedg, fxg, secs):
    ins = ["-i", voice, "-i", os.path.join(out, "bed.wav"), "-i", os.path.join(out, "fx.wav")]
    run(["ffmpeg", "-hide_banner", "-v", "error", "-y", *ins, "-filter_complex", graph(D, bedg, fxg) + ";[bd]anull[m];[fd]anull[fo]",
         "-map", "[m]", os.path.join(out, "_m.wav"), "-map", "[fo]", os.path.join(out, "_f.wav"),
         "-map", "[v]", os.path.join(out, "_v.wav")])
    m, sr = sf.read(os.path.join(out, "_m.wav"))
    v, _ = sf.read(os.path.join(out, "_v.wav"))
    f, _ = sf.read(os.path.join(out, "_f.wav"))
    m, v, f = m.mean(1), v.mean(1), f.mean(1)
    n = min(len(m), len(v), len(f))
    hop = int(0.05 * sr)
    fr = np.array([np.sqrt((v[i:i + hop] ** 2).mean()) for i in range(0, n - hop, hop)])
    thr = fr.max() * 10 ** (-30 / 20)
    active = np.repeat(fr > thr, hop)
    active = np.concatenate([active, np.zeros(n - len(active), bool)])
    rep = []
    for a, b, name in secs:
        i, j = int(a * sr), min(n, int(b * sr))
        sel = active[i:j]
        if sel.sum() < sr * 0.3:
            continue
        rep.append((name, a, b, rms_db(v[i:j][sel]) - rms_db(m[i:j][sel]), rms_db(v[i:j][sel]) - rms_db(f[i:j][sel])))
    for p in ("_m.wav", "_f.wav", "_v.wav"):
        os.remove(os.path.join(out, p))
    return rep


def mix(part_dir, audio=False):
    part_dir = os.path.abspath(part_dir)
    spec = yaml.safe_load(open(os.path.join(part_dir, "part.yaml")))
    out = os.path.join(part_dir, "out")
    voice = os.path.join(part_dir, spec.get("voice", "voice.mp3"))
    D = spec.get("duration") or probe(voice)
    D = float(D)
    mcfg = spec.get("mix", {}) or {}
    gap, fx_off = mcfg.get("gap", 11.5), mcfg.get("fx_offset", 3)
    secs = [(a, b, f"{a:.1f}-{b:.1f}s/{lv}") for a, b, lv in json.load(open(os.path.join(out, "sections.json")))]
    bedg = mcfg.get("bed_db", -18.0)
    for it in range(4):
        rep = measure(out, D, voice, bedg, bedg + fx_off, secs)
        if not rep:
            break
        lo = min(r[3] for r in rep)
        mean = float(np.mean([r[3] for r in rep]))
        # loudest section must stay >= 10 dB under; on average aim for `gap`
        adj = max(10.0 - lo, 0) if lo < 10.0 else (gap - mean if abs(mean - gap) > 1.0 else 0)
        if lo + adj < 10.0:
            adj = 10.0 - lo
        if abs(adj) < 0.25:
            break
        bedg -= adj
    print(f"bed gain {bedg:.1f} dB, fx gain {bedg + fx_off:.1f} dB")
    for name, a, b, vm, vf in rep:
        flag = "" if 9.8 <= vm <= 13.5 else ("  <-- music too loud" if vm < 9.8 else "  (music quiet)")
        flag += "  <-- sfx loud" if vf < 6 else ""
        print(f"  {name:22s} voice-over-music {vm:5.1f} dB   voice-over-sfx {vf:5.1f} dB{flag}")
    ins = ["-i", voice, "-i", os.path.join(out, "bed.wav"), "-i", os.path.join(out, "fx.wav")]
    G = graph(D, bedg, bedg + fx_off) + f";[v][bd][fd]amix=inputs=3:normalize=0:duration=longest,atrim=0:{D}"
    err = run(["ffmpeg", "-hide_banner", *ins, "-filter_complex", G + ",loudnorm=I=-14:TP=-1.5:LRA=11:print_format=json",
               "-f", "null", "-"])
    j = json.loads(err[err.rindex("{"):err.rindex("}") + 1])
    mi = (f"measured_I={j['input_i']}:measured_TP={j['input_tp']}:measured_LRA={j['input_lra']}:"
          f"measured_thresh={j['input_thresh']}:offset={j['target_offset']}")
    mixp = os.path.join(out, "mix.wav")
    run(["ffmpeg", "-hide_banner", "-v", "error", "-y", *ins, "-filter_complex",
         G + f",loudnorm=I=-14:TP=-1.5:LRA=11:{mi}:linear=true,aresample={SR}", "-c:a", "pcm_s24le", mixp])
    e = run(["ffmpeg", "-hide_banner", "-i", mixp, "-af", "ebur128=peak=true", "-f", "null", "-"])
    I = [l for l in e.splitlines() if l.strip().startswith("I:")][-1].split()[1]
    TP = [l for l in e.splitlines() if "Peak:" in l][-1].split()[1]
    print(f"mix.wav: {I} LUFS, true peak {TP} dBFS, {D:.2f}s")
    if audio:
        p = os.path.join(out, "audio_preview.mp3")
        run(["ffmpeg", "-v", "error", "-y", "-i", mixp, "-c:a", "libmp3lame", "-b:a", "192k", p])
        print(p)
    return mixp


def upload(part_dir, mb=30.0):
    out = os.path.join(os.path.abspath(part_dir), "out")
    src = os.path.join(out, "final.mp4")
    D = probe(src)
    vk = int((mb * 8 * 1024 * 0.95) / D - 192)
    dst = os.path.join(out, "upload.mp4")
    log = os.path.join(out, "x264pass")
    for p in (1, 2):
        run(["ffmpeg", "-v", "error", "-y", "-i", src, "-c:v", "libx264", "-preset", "medium", "-b:v", f"{vk}k", "-pass", str(p),
             "-passlogfile", log] + (["-an", "-f", "mp4", "/dev/null"] if p == 1 else
                                     ["-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", dst]))
    print(dst, f"{os.path.getsize(dst) / 1048576:.1f} MB at {vk}k")
    return dst


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("part")
    ap.add_argument("--audio", action="store_true")
    ap.add_argument("--upload", type=float)
    a = ap.parse_args()
    if a.upload:
        upload(a.part, a.upload)
    else:
        mix(a.part, a.audio)
