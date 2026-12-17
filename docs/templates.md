# part.yaml cheat sheet (Worth It with Harshith engine)

All positions are 1920x1080 layout px. On-image layers use IMAGE fractions [u, v] (0..1 of the shot's photo) and follow the push/pan; add `px: true` to use layout px.
Anchors (`at`, `until`, `from`): `3.2` s | `word` | `word#2` | `el nino` | `word+0.3` | `word.end` | `+0.5` (from shot start) | `end-0.4` (from shot end). Word anchors on layers get a 0.12 s lead, shot cuts 0.05 s.

```yaml
voice: voice.mp3
duration: 41.1                 # optional (default = voice length)
theme:                         # NEW look per video. Never black + gold.
  accent: "#F09230"            # caption keyword / outlines
  accent2: "#FFD640"           # pops, VS, subscribe
  text: "#F0E6D0"              # small lines (cream)
  loss: "#E0402F"              # red = loss/danger only
  band: 0.65                   # caption shadow band opacity
  font_caption: cinzel         # roles: caption, small, label, number, punch
  font_small: cormorant
  fonts: {mono: "ofl/ibmplexmono/IBMPlexMono-Bold.ttf"}   # any Google Fonts path, downloaded on demand
  grade: {contrast: 0.18, sat: 0.88, shadows: [0, .02, .05], highs: [.03, .01, -.02], lift: 0.02}   # ONE film grade, all images
  desk: 6                      # image used as the desk for doc shots (else procedural wood)
  vignette: 0.75
  grain: 0.03
hits: [greedy]                 # extra shake hits
shots:
  - {type: photo, img: 1, ...}  # first shot starts at 0; others need `at`
  - {type: doc, at: read, tr: whip, ...}
music: {...}                   # see bottom
mix: {gap: 11.5, fx_offset: 3}
```

## Shots (`tr:` = transition INTO the shot: cut | whip | flash | fade | dip | xfade | ink)
| type | fields | example |
|---|---|---|
| photo | img, zoom [a,b], focus [[x,y],[x,y]] (image fractions, pan), grade (film/dark/mono/none), dim, bloom, desat (true or anchor) | `{type: photo, img: 4, zoom: [1.0, 1.15], focus: [[.5,.6],[.5,.4]]}` |
| doc | img (page/PDF render), hl [[x0,y0,x1,y1, at, dur?]] page fractions, side right/left/bottom, rot, width, zoom, focus, hl_color | `{type: doc, img: 10, hl: [[.1,.3,.9,.34, "frozen"]]}` |
| cards | items [{img, label, tag, at}] (1-3), bg (img or desk), stamp {at, on: index} dims the others | `{type: cards, items: [{img: 5, label: KERALA}, {img: 6, label: BIHAR}]}` |
| counter | img (bg), value [from,to], at, until, prefix, suffix, decimals, label, label_shadow (soft black shadow, no box), color, grouping indian/plain | `{type: counter, img: 2, value: [0, 543], at: five, until: seats, label: "Lok Sabha seats"}` |
| map | img (map/earth photo), trails [{from [u,v], to [u,v], at, arc, color}], pins [{at_pt [u,v], label, at}], zoom, focus | `{type: map, img: 7, trails: [{from: [.3,.4], to: [.6,.7], at: delhi}]}` |
| split | left {img, label, at}, right {img, label, at}, vs (true), at_right, divider | `{type: split, left: {img: 3, label: SOUTH}, right: {img: 4, label: NORTH}}` |
| cutout | img (bg), fg (NN_cut png), fg_x, fg_h, side, bg_blur, bg_dim | `{type: cutout, img: 8, fg: 09_cut}` |
| quiet | img (very dim), text, at | `{type: quiet, text: "And then..."}` |
| title | title, sub, sub_at, img, logo, color, size | `{type: title, title: "THE SEAT FREEZE", sub: "How 1976 still decides your vote"}` |
| endcard | question, line, subscribe_at, img, logo | `{type: endcard}` |

## Layers (`layers:` list on any shot; `at`/`until` anchors)
| type | fields | note |
|---|---|---|
| caption | small, big, at, until, color (accent/accent2/loss/#hex), pos (center / top-left), y, size | THE standard caption. small = 4-6 word FACT, not a repeat of the narration. Reframe the photo if the subject sits behind it. |
| punch | text, at, dur (1.2), color, size | 1-2 per part, dead-centre over dimmed blur, shake |
| box | text, x, y, size, color, bar, font, anchor, boxless (shadow-only text) | plain label in a black box |
| pop | text, x, y, size, color (accent2), rot, boxless | spring-in keyword box + shake |
| stamp | text, sub, x, y, size, rot, color (loss) | slam + shake + flash |
| counter | same fields as the counter shot + x, y | number over any shot |
| source | text, x, y, size | small source / ILLUSTRATIVE plate |
| dim | at, until, amount, fade | quiet beat darkening |
| outline | pts [[u,v],...], closed, fill (0-1), dashed, width, color, dur | glowing outline around a real thing |
| ticks | from [u,v], to [u,v], n, labels, dur | measurement ticks on a real object |
| grid | quad [TL,TR,BR,BL], n [cols,rows], dur, alpha | grid laid in perspective on the ground |
| slash | from, to, color (loss) | red slash for "out" items (pair with shot `desat`) |
| route | pts (2 = arc via `arc`), dashed, dur | animated path + arrowhead |
| marker | at_pt [u,v], label | pulsing pin |
| sweep | at, dur | light shine across the frame |
| typed | text, x, y, size, rate, font | typewriter line |
| image | img (sprite / NN_cut) or card: true (+label, w), x, y, h, rot | pop an image in |

## music:
```yaml
music:
  bpm: 100
  ostinato: santoor          # pluck | santoor | marimba | piano  (always on, soft)
  drums: dhol                # kit | dhol | none
  bars_per_chord: 2
  sections:
    - {from: 0, chords: [Dm, Bb], level: 0}          # 0 calm, 1 pulse, 2 driving, 3 full, warm (piano, no drums)
    - {from: "every", chords: [Dm, Bb, C, A], level: 2}
    - {from: "worth", chords: [D], level: warm}
  quiet: [["wrong-1.0", "wrong"]]                    # music drops out, reverse swell in
  hits: [{at: wrong, type: braam}, {at: worth, type: drop}]   # braam boom sub riser reverse drop tom chime stamp whoosh; `shot:5` anchors ok
  sfx: auto                  # auto SFX from shots (whips, paper, highlights, stamps, counters, trails...)
```

## Finance layers (templates_c.py, added for the Rupee/Gold video, Dec 2026)
| type | fields | note |
|---|---|---|
| pricetag | at_pt [u,v] (thread tied here), x, y, w, h, title, value [from,to], in, at, until, prefix, color_end, delta {text, at, color, dx, dy} | jeweller's tag swings in, price rolls, delta chip springs in |
| sms | at_pt [u,v] (phone screen), w, scale, app, when, lines [..], value {from, to, at, until, prefix, label}, color, glow | bank alert lands on a real phone, number inside rolls |
| meter | x, y, w, scale [lo,hi], ticks, value [from,to], in, at, until, title, left_label, right_label, decimals, prefix, slice {from, to, at, label, color} | glass gauge with sliding needle + highlighted band |
| trend | pts [[u,v]..] (or px: true), at, dur, color, fill, width, jitter, seed, end_label, label_dx, label_dy, size | glowing market line drawn across a photo, pulsing head dot |

Transition `tr: zoom` = punch-through (outgoing shot rushes into the lens, incoming lands from 1.3x with blur).

## Light data board (templates_c.py) - mix infographic scenes with photo scenes
| type | fields | note |
|---|---|---|
| board (shot) | style (ledger default / grid), paper, rule, margin, tint, glow [c1,c2], zoom, tag {text, at, bar}, cards [{img, x, y, w, h, at, until, rot, focus}] | light grid board, photos as white-bordered cards, slate tag top-left |
| pill (layer) | text or value [a,b] (rolls), x, y, size, color, fg, prefix, suffix, at, until, sub, sub_at, shake | big rounded number/keyword pill (+ sub pill) |
| bars (layer) | x, y (baseline), w, h, max, items [{label, value, color, at, text}] | growing bar comparison, values on top |
| dots (layer) | x, y, n, cols, r, gap, at, legend, groups [{count, color, at, label, label_x, label_y}], scatter, seed | waffle / seat-style dot grid, groups recolour with a pop |
| text (layer) | text, x, y, size, color, font, at, until, anchor | dark text on the board |
`meter` also takes `light: true` for a white panel on boards.
`board` styles: ledger | guilloche (banknote engraving, used in Rupee/Gold) | frosted (bg_img blurred) | market | mesh | marble | grid. `bars` items take color2 (gradient bottom) and text_color; `meter` light:true + left_label_color/right_label_color.
| trail (layer) | pts [[x,y]..] px stops, in, times [anchors when coin leaves stop i], dur, lift, color, coin, coin_color | ₹ coin travels along glowing arcs between stops |
`trend` takes light: true (cream halo label for boards).
`meter` hide_value: true hides the needle number (use when a pill shows the value). `doc` takes style: guilloche (board backdrop as desk). `trail` takes until.
| splitbar (layer) | x (left), y, w, h, total, in, segs [{value, color, at, dur, label, text, label_side above/below, size}] | one total bar filled part by part (e.g. global crash vs rupee rally) |
YAML trap: quote anchors that YAML reads as booleans: "on", "off", "yes", "no", "true", "false".
`pricetag` takes suffix (e.g. " g").
| loangauge (layer) | x, y, in, gold [from,to] (lakh), loan, max, gold_at, loan_at, dial_at, fall_at, fall_until, limit (0.75), limit_label, bar_w, dial_r | gold-loan LTV panel for light boards: GOLD VALUE + LOAN bars, semicircle dial = loan ÷ gold with dashed RBI limit; when the gold bar shrinks (dashed ghost of old value) the dial crosses the limit and turns coral by itself |
| pumpdisplay (layer) | x, y, w (640), in, at, until, value [from,to], decimals (2), size (132), title, footer, led (#FFB03A), stuck {text, at, color} | fuel-pump LED price panel: teal header, dark LED window with unlit 888.88 ghost digits, rolling glowing price, footer line; `stuck` chip slams in under it. Add `led: "ofl/sharetechmono/ShareTechMono-Regular.ttf"` to theme fonts for LED digits |
