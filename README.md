# wiv-engine

Video editing engine for the YouTube channel **Worth It with Harshith**: turns a voice recording + images + a short `part.yaml` shot list into a finished video (motion graphics, captions, synthesized music, mix). Used by the Claude `video-editor` skill.

```bash
git clone --depth 1 https://github.com/harshithreddy922/wiv-engine /home/claude/wiv-engine
python3 /home/claude/wiv-engine/wiv/setup_env.py          # deps + fonts (once per session)
P=/path/to/part                                           # contains part.yaml, voice, script.txt; images in P/img or ../img
python3 wiv/prep_images.py VIDEO_DIR file1 file2 ...      # -> img/NN.png (Gemini sparkle removed, --blur, --cutout)
python3 wiv/align.py $P                                   # -> words.json from script.txt + voice
python3 wiv/render.py $P --list --sheet                   # shot times + contact sheet (out/sheet.jpg)
python3 wiv/music.py $P && python3 wiv/mix.py $P --audio  # out/mix.wav + out/audio_preview.mp3
python3 wiv/render.py $P --final                          # out/final.mp4 (cached per shot)
python3 wiv/mix.py $P --upload 30                         # optional: out/upload.mp4 under 30 MB
```
Shot list reference: [docs/templates.md](docs/templates.md). Test part: `test/`.
