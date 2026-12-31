<div align="center">

# 🎬 Video Reverse Engineer

### Reverse-engineer any viral video edit into code you can read, diff and re-render.

Drop in a TikTok, Reel, Short or trailer. Get back every cut, beat, zoom, whip, speed ramp, flash and caption as a structured **Edit AST**.<br>
Then reuse it as a **video template** on **your own footage and music**: like a CapCut template, but made from any edit you choose.

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyPI](https://img.shields.io/pypi/v/editast?color=3776AB)](https://pypi.org/project/editast/)
[![Try it online on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Try%20it%20online-Hugging%20Face%20Space-yellow)](https://huggingface.co/spaces/pranav1321/video-reverse-engineer)
[![Tests](https://github.com/Pranav-Conova/video-reverse-engineer/actions/workflows/tests.yml/badge.svg)](https://github.com/Pranav-Conova/video-reverse-engineer/actions/workflows/tests.yml)
[![Benchmark](https://img.shields.io/badge/benchmark-0.994%20overall-blueviolet)](#-accuracy)
[![Runs offline](https://img.shields.io/badge/runs-100%25%20offline%20on%20CPU-orange)](#-install)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](https://github.com/Pranav-Conova/video-reverse-engineer/blob/main/LICENSE)
[![PRs welcome](https://img.shields.io/badge/PRs-welcome-ff69b4)](https://github.com/Pranav-Conova/video-reverse-engineer/blob/main/CONTRIBUTING.md)
[![Good first issues](https://img.shields.io/github/issues/Pranav-Conova/video-reverse-engineer/good%20first%20issue?label=good%20first%20issues&color=7057ff)](https://github.com/Pranav-Conova/video-reverse-engineer/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22)
[![GitHub stars](https://img.shields.io/github/stars/Pranav-Conova/video-reverse-engineer?style=social)](https://github.com/Pranav-Conova/video-reverse-engineer/stargazers)

[**Quick start**](#-quick-start) · [**What it finds**](#-what-it-extracts) · [**Real results**](#-what-10-viral-car-edits-have-in-common) · [**How it works**](#%EF%B8%8F-how-it-works) · [**Accuracy**](#-accuracy) · [**FAQ**](#-faq) · [**Roadmap**](#%EF%B8%8F-roadmap)

<br>

![Video Reverse Engineer on a vertical BMW car edit: the video plays on the left, and the HTML report on the right follows a playhead through one cut per beat, zoom and whip transitions, RGB-split hits and the typed-out title, with the Edit AST scrolling underneath](https://raw.githubusercontent.com/Pranav-Conova/video-reverse-engineer/main/docs/car-edit-demo.gif)

<sub>A [BMW edit by urboyliam](https://www.youtube.com/shorts/N-va3tJzyT0), reverse-engineered: 116 BPM, and after the drop at 4.3 s it cuts on every beat (18 of 19 shots).<br>See [its full EditScript](https://github.com/Pranav-Conova/video-reverse-engineer/blob/main/examples/demo-car-edit/youtube_N-va3tJzyT0.edit). Rendered with Remotion ([demo/](https://github.com/Pranav-Conova/video-reverse-engineer/tree/main/demo)).</sub>

</div>

---

## 📖 What is Video Reverse Engineer?

**Video Reverse Engineer** (Python package and CLI: `editast`) is an open-source, offline tool that reverse-engineers a finished video edit into a structured, timestamped description of how it was made. Give it a TikTok, Instagram Reel, YouTube Short or film trailer, and it detects every cut, transition, zoom, pan, whip, speed ramp, flash, colour effect and on-screen caption, measures the music's BPM, beats and drop, and writes it all as an **Edit AST** (abstract syntax tree) in JSON, a readable text language called **EditScript**, and an interactive HTML report. The same AST can then be used as a template: `editast render` re-creates the edit with your own clips, timed to the beats of your own song.

In short, it is a **video analyzer**, a **scene detection** and **beat sync** tool, a **BPM detector** for the soundtrack, and a **video template maker** in one: point it at any edit and get a reusable template, much like a CapCut template that you make yourself from any video.

| | |
|---|---|
| **Type** | Command-line tool and Python library |
| **Package / command** | `editast` |
| **Input** | A video file, or a URL from any site [yt-dlp](https://github.com/yt-dlp/yt-dlp) supports (YouTube, TikTok, Instagram …) |
| **Output** | Edit AST (`.edit.json` + JSON Schema), EditScript (`.edit`), HTML timeline report, re-rendered MP4 |
| **Detects** | Shot boundaries, transitions, camera motion, speed ramps, freeze frames, colour grade and flashes, captions (OCR), BPM, beat grid, downbeats, drops, sections, edit patterns |
| **Runs on** | CPU only, fully offline. No GPU, cloud API or API key |
| **Language** | Python 3.10+ |
| **License** | MIT |

## 🤔 Why?

Every viral edit follows a recipe: *hold the hook, build, then cut on every beat after the drop, punch-zoom on the hit, flash on the snare.* Editors learn these recipes by scrubbing frame by frame through other people's videos.

**Video Reverse Engineer does that scrubbing for you.** It watches the video, listens to the music, and writes the recipe down as a tree of precise, timestamped edit decisions:

- 🔍 **Learn** exactly how a viral edit was built: every cut, effect and transition, aligned to the beat.
- 📊 **Analyze at scale**: run 100 videos and find what the top performers have in common.
- 📉 **Spot format drift**: see which editing habits are changing in your niche, and which are worn out.
- 🔁 **Re-create**: pick a song, let `fit` choose the edit that suits it, and render it with your clips on the song's beats.
- 🧪 **Diff and compare**: two edits, two versions, or your edit against the one that went viral.

It is the difference between *"this edit feels fast"* and *"this edit cuts every beat at 116 BPM after a 4.3 s hook, with a zoom transition and RGB split on the drop."*

## ⚡ Quick start

```bash
pip install "editast[ocr,fetch]"

editast analyze "https://www.youtube.com/shorts/N-va3tJzyT0"
```

That one command downloads the video and writes three files to `out/`:

| File | What it is |
|---|---|
| `*.edit.json` | The full Edit AST as JSON (with a JSON Schema). Use it in code. |
| `*.edit` | **EditScript**: a readable text language for edits that round-trips losslessly. |
| `*.report.html` | A self-contained, interactive timeline report. Open it in a browser. |

It also prints a tree and a plain-English summary to the terminal.

## 🧬 What it extracts

```
Edit
├── media      size, fps, duration, aspect
├── music      BPM, beat grid, downbeats, onsets, drops, energy, audio sections
├── timeline
│   └── section (hook / build / drop / outro …)
│       ├── shot   timing, length in beats, on-beat?, look, layout, motion
│       │   └── effects: zoom · pan · rotate · shake · speed ramp · freeze ·
│       │                flash · blur · invert · rgb_split
│       └── transition: cut · flash · fade · dissolve · whip · zoom · spin · glitch
├── overlays   burned-in text and captions (OCR, word-by-word timing)
├── patterns   inferred rules, e.g. "cuts land every beat", "zoom on the drop"
└── stats      pacing, shot lengths, cut-on-beat ratio, effect mix
```

### It infers the *rules* of the edit, not just the events

These are real `patterns` from the BMW edit above, written by the tool:

```
pattern p1 cut_every_n_beats(n=1.0, section="drop")        "In the drop, the edit cuts every beat (0.52 s at 116 BPM); 18 of 19 shots follow it."
pattern p2 pacing_accelerates_at_drop(ratio=3.788)         "Cutting speeds up when the drop hits: 0.49 -> 1.86 cuts per second (3.8x faster)."
pattern p3 effect_on_drop:rgb_split                        "A rgb split effect lands right on the drop (4.29 s)."
pattern p4 effect_on_drop:zoom                             "A zoom transition lands right on the drop (4.29 s)."
pattern p6 recurring_source(groups=["A","B","C","D"])      "The edit cuts away and comes back to the same clip 18 times."
```

### And every decision is precise and timestamped

```
shot s4 2.1667s..4.20s frames 65..126 beats 3.93 group A {
  rotate s4.rotate1 2.1667s..4.0523s 0.0deg->-3.7771deg conf 0.598
  zoom   s4.zoom1   2.1879s..2.8318s 1.0->0.8771 punch center 0.2422,0.8529 digital conf 0.906
}
transition t3 whip 2.1667s..2.20s s3->s4
```

### Watch a video with its edit running underneath

`editast xray` turns the AST back into something you can see and hear: the video on top, and its timeline moving past a fixed playhead below, in sync.

```bash
editast xray out/clip/clip.edit.json --video clip.mp4   # -> out/clip.xray.mp4, with sound
```

![A frame of an X-ray video: a film trailer plays on top, and below it a playhead crosses the beats, cuts, clips, effects and texts of its edit](https://raw.githubusercontent.com/Pranav-Conova/video-reverse-engineer/main/docs/xray.jpg)

<sub>The trailer of Sintel as an X-ray (© Blender Foundation, <a href="https://durian.blender.org">durian.blender.org</a>, CC BY 3.0).</sub>

It shows the beats, every cut (a filled dot is on the beat) and the clips as a film strip, where the letters of the clip on screen light up wherever the edit returns to it. Effects, texts and the rule behind what you see run along. Use it to explain an edit, or to check an analysis: a cut that was missed or invented is obvious when it plays. The result contains the original video, so publish it only where you may use that video.

## 🚗 What 10 viral car edits have in common

We ran the tool on the 10 most-viewed car edits from a set of YouTube Shorts searches (**1.1M to 9.4M views**) with one command:

```bash
editast batch https://www.youtube.com/shorts/kDdC6N4Q8O8 https://www.youtube.com/shorts/NRBvrNAw2uQ ... -o out/yt
```

The recipe behind the views:

| Finding | Data |
|---|---|
| 🎵 **Build, then drop** | The drop comes 35–61% of the way in. Median pace goes from **~9 cuts/min before it to 61 after**. |
| ⏳ **A long opening** | 6 of 10 hold the first shot for **4 s or more** (title card, logo, or one slow cinematic shot). |
| 🥁 **Cuts on the beat** | **73–97%** of cuts land on a beat where the beat grid is reliable. Median shot: 1–2 beats. |
| 🎥 **Constant camera motion** | Zooms (~14 per video), pans and rotations in **every** video. Speed ramps and flash frames in 7 of 10. |
| ✂️ **Few transition types** | Hard cuts dominate. Fades to black in 7, flash and whip transitions in 5 each. |

Per-video tables and frame-by-frame accuracy notes: [examples/youtube-car-edits](https://github.com/Pranav-Conova/video-reverse-engineer/tree/main/examples/youtube-car-edits).

## 🎞️ It works on film trailers too

![Video Reverse Engineer on the Dune trailer: the video plays on the left with its Edit AST scrolling underneath, and the HTML timeline report on the right follows a playhead through cuts, flashes, fades, zooms, pans and rotations](https://raw.githubusercontent.com/Pranav-Conova/video-reverse-engineer/main/docs/demo.gif)

<sub>24 s of the Dune trailer (© Warner Bros. Pictures & Legendary) next to its Edit AST and HTML report, in sync.</sub>

## 🛠️ Usage

```bash
editast analyze clip.mp4            # -> out/clip/clip.edit.json, clip.edit, clip.report.html
editast analyze "https://..."       # any URL yt-dlp supports: YouTube, TikTok, Instagram ...
editast xray out/clip/clip.edit.json --video clip.mp4   # play the video with its edit running underneath, in sync
editast show out/clip/clip.edit.json --format tree   # tree | dsl | compact | json | summary
editast flashcheck remix.mp4        # does it flash faster than the photosensitivity limits allow?
editast batch videos/ -o out/batch  # what do many viral edits have in common?
editast retention out/clip/clip.edit.json retention.csv  # which edit decision sits where viewers leave?
editast compare a.edit.json b.edit.json             # structural similarity of two edits
editast drift --baseline out/september --recent out/december  # which editing habits changed, and which are worn out?
editast fit song.mp3 examples/youtube-car-edits   # rank edits as templates for a song, write the best one's AST
editast shotlist out/clip/clip.edit.json            # what to film to remake it: footage, camera and text per clip
editast render out/clip/clip.edit.json --clips my_footage/ --music song.mp3 --fit -o remix.mp4
editast vary out/clip/clip.edit.json                # variants for an A/B test, each with one editing decision changed
editast export out/clip/clip.edit.json              # -> clip.fcpxml for DaVinci Resolve / Final Cut (-f xml or -f edl for Premiere)
editast midi out/clip/clip.edit.json                # -> clip.mid: tempo, bars and every cut, to write music that fits
editast bench --n 5                 # score the analyzers on synthetic ground truth
editast schema -o edit.schema.json  # JSON Schema of the Edit AST
```

### 👀 Find the cut that loses your viewers

YouTube Studio shows *when* viewers leave. `retention` shows what the edit did at that moment. Export the video's audience retention from Studio as `.csv` (it downloads a `.zip`), then:

```bash
editast analyze my_video.mp4
editast retention out/my_video/my_video.edit.json "Audience retention.zip"
```

Example output (a real edit with a made-up curve):

```text
 youtube_kDdC6N4Q8O8: 32.1 s, seen in steps of 0.32 s
  section     from       to       viewers   change
 ──────────────────────────────────────────────────
  hook       0.0 s    2.3 s   100% -> 82%     -18%
  build      2.3 s    6.2 s    82% -> 73%     -11%
  drop       6.2 s   27.2 s    73% -> 54%     -26%
  outro     27.2 s   32.1 s    54% -> 51%      -6%
average viewed: 63% of the video; still watching after 3 s: 79%
10.11-10.43 s, drop: viewers leave, -5.2% (normal here: -0.4%)
  on screen: shot s4 for 3.9 s
  the edit: 9.35 s: zoom, 10.00 s: zoom
25.52-25.84 s, drop: viewers stay or come back, +3.5% (normal here: -0.4%)
  on screen: shot s8 for 0.7 s
  the edit: 24.84 s: cut, 25.14 s: zoom, 25.52 s: dissolve transition + pan, 25.77 s: zoom
19.42-19.74 s, drop: viewers leave, -3.9% (normal here: -0.4%)
  on screen: shot s6 for 0.3 s
  the edit: 18.87 s: zoom, 19.14 s: cut + pan, 19.29 s: zoom, 19.46 s: blur and 2 more
```

A moment is listed when viewers leave, or come back, clearly faster than in the parts around it and than the curve jitters anyway, so a video that loses viewers steadily gets no list, or now and then one weak moment by chance. When a replayed part ends and the curve only falls back to its trend, the list says so instead of blaming the edit. You also get `<name>.retention.json`, and `<name>.retention.html`: the timeline report with the curve drawn under your cuts, effects and beats.

- **Input**: Studio's `.zip` or `.csv` export, a YouTube Analytics API result, or your own `.csv` with the columns `time` (seconds) and `retention` (%) and at least 20 rows, for platforms without an export.
- **Few views**: the number of views is worked out from the values of the curve. With a small audience it takes a bigger drop to be listed, and under 100 views you get a warning.
- **Whole percentages** do not tell the number of views, so only large drops are listed: about 6% with most viewers left, 10% with half and 20-25% with a fifth of them left, more where the curve is steep. Give one or two decimals if you can.
- **Resolution**: the curve has about 100 points, so it sees 0.3 s of a 30 s Short but only 6 s of a 10 minute video. A section shorter than that gets no number.
- A drop-off next to a cut is a lead to test in your next edit, not proof that the cut caused it.

### 🔁 Turn any edit into a video template

Found an edit you love but no template for it? Make one. The Edit AST works like a CapCut or After Effects template: the cuts, zooms, transitions and beat timing stay, and your clips and your song go in.

```bash
editast analyze viral.mp4
editast render out/viral/viral.edit.json --clips my_footage/ --music my_song.mp3 --fit -o mine.mp4
```

`--fit` moves every cut and effect onto your song's detected beats and starts the song where the viral edit's drop lands on your song's drop, so the structure of the edit hits *your* beats. (`--retime` only changes the tempo.) The loop is tested end to end: analyze → re-time → render → analyze again recovers the new song's tempo and every cut.

No footage yet? `shotlist` says what to film. For every clip of the edit it lists the length you need (counted the way `render` uses it up), what the camera does, what is added in the edit, and where text goes. This is one of the five clips of the BMW edit above:

```bash
editast shotlist out/viral/viral.edit.json --video viral.mp4 -o out/viral
```

```text
14.4 s, 23 shots from 5 clips, at least 14.3 s to film, vertical 500x1080
...
Clip 4: at least 2.4 s in 5 pieces, the longest 0.6 s
  Shots 6, 10, 14, 18, 22, the first at 0:04.7
  Film it: still camera (shot 10)
  Film it or add it later: pan left and tilt down (shots 14, 18)
  Slow motion: about 0.71x in shots 14, 22. Film at 50 fps to keep it smooth
  In the edit: zoom out (shots 6, 14, 18, 22); RGB split (shots 14, 18, 22)
```

With `-o` it also writes a table for Google Sheets or Notion and a page to print or open on your phone, with a frame of the original video for every clip. The list cannot know the subject, the shot size or the light; those frames show them. The lengths belong to the edit's own tempo: for another song, run `editast fit` first and list the edit it writes.

Not sure which edit suits your song? Give `fit` a folder of analysed edits and it ranks them by how little each has to be stretched or trimmed:

```bash
editast fit my_song.mp3 examples/youtube-car-edits -o out/fit
editast render out/fit/my_song.<best>.edit.json --clips my_footage/ --music my_song.mp3 --music-start <S> -o mine.mp4
```

### ⚡ Check an edit for unsafe flashing

Fast flashing can trigger seizures in people with photosensitive epilepsy, and 7 of the 10 viral car edits above use flash frames. Check a video before you publish it:

```bash
editast flashcheck party.mp4 --edit party.edit.json -o out/
```

```text
party.mp4: 8.0 s, 240 frames at 30 fps
over the limit: 5 flashes in the second from 3.97 s (3 are allowed)
- 3.97-5.00 s: up to 5 flashes a second over 100% of the frame (general); in the edit: 5 flash transitions (t3, t4, t5, t6, t7), 1 cut (t8)
```

It measures the frames against the limits of [WCAG 2.2](https://www.w3.org/TR/WCAG22/#dfn-general-flash-and-red-flash-thresholds) and [ITU-R BT.1702](https://www.itu.int/rec/R-REC-BT.1702-3-202311-I): more than three flashes, or red flashes, in any one second over more than a quarter of the frame, also when several areas flash in turn. With `--edit` it names the cuts, flashes and inverts behind each one, so you know what to slow down or soften. The exit code is 1 when the video is over the limit, so a publishing script can stop there. `-o` also writes `party.flashes.json`.

This is a screening aid, not a certified test such as Harding FPA. "No flashing above the limits found" does not mean that a video is harmless for everyone: stripes and HDR are not checked, and on a large screen a smaller flashing area can already be too much.

### 🎬 Open the edit in DaVinci Resolve, Premiere or Final Cut

```bash
editast export out/viral/viral.edit.json                 # FCPXML: clips, dissolves, markers on beats and the drop
editast export out/viral/viral.edit.json -f edl          # CMX 3600 EDL: cuts only, opens almost anywhere
editast export out/viral/viral.edit.json -f edl --drop-frame  # drop-frame timecode at 29.97 or 59.94 fps
editast export out/viral/viral.edit.json -f otio         # OpenTimelineIO: the same content as the FCPXML
editast export out/viral/viral.edit.json --clip A=footage/drift.mp4 --clip B=footage/onboard.mov  # link your own clips
```

Every shot becomes a clip on the timeline. Its source is an offline placeholder named after the shot's source group (`A.mov`, `B.mov` ...): shots that look like the same footage share a placeholder. Relink the placeholders to your own clips, or name them up front with `--clip GROUP=PATH`, and the edit becomes a template you can finish by hand. Relink them all to the original video and the timeline replays the original edit, because each clip starts at the shot's time in that video. Your own clips must be at least as long as the original video for that to line up; otherwise slip each clip after relinking.

Section starts (hook, build, drop) and the drop are chapter markers. Beats and styled transitions (whip, zoom, spin ...) are markers, so you can rebuild them in your editor. Dissolves and fades become cross-dissolves. **OpenTimelineIO** (`-f otio`) has the same content; according to their release notes and announcements, DaVinci Resolve 18.5+, Avid Media Composer 2025.6+, Kdenlive 25.04+ and recent versions of Premiere Pro import it. It has no field for the frame size, so create a project in the video's size first. Kdenlive does not ask for missing files on import, so name all your clips with `--clip` there.

In DaVinci Resolve use **File > Import > Timeline**. Final Cut Pro opens the FCPXML directly. Premiere Pro cannot read FCPXML: export with `editast export ... -f xml` to write Final Cut Pro 7 XML with the dissolves and markers, or import the EDL, which has cuts only. Nobody has imported that XML into Premiere Pro or DaVinci Resolve yet.

### 📉 See when a format wears out

Is the recipe that worked in September still working, or is everyone using it by now? `drift` compares two sets of analysed edits (last quarter against this month, your videos against a competitor's) and shows which editing habits moved:

```bash
editast batch september/ -o out/september && editast batch december/ -o out/december
editast drift --baseline out/september --recent out/december -o out/drift
editast drift --baseline out/september --recent out/december --candidate my_draft.edit.json   # is my draft fresh?
```

Example output (shortened, from two sets of made-up edits):

```text
                format drift: 12 baseline vs 10 recent video(s)

  feature                      baseline   recent    change   drift   status
 ──────────────────────────────────────────────────────────────────────────────
  hook (opening shot)            3.53 s   1.92 s      -46%    0.75   saturated
  median shot                    0.88 s   0.62 s      -30%    1.00   drifting
  cut rate                       56/min   79/min      +42%    1.00   drifting
  speed-up at the drop             1.5x     1.2x      -16%    0.50   drifting
  transitions: whip                  4%      25%   +21 pts    0.20   drifting
  videos with rotate effects        58%      30%   -28 pts    0.08   stable
  patterns: hook_text               33%     100%   +67 pts    0.55   saturated

      drift: 0 = what chance alone gives, 1 = the two sets do not overlap
overall: drifting, drift 0.58 (7 drifting, 2 saturated, 3 stable, 0 inconclusive)
- hook (opening shot) got shorter: 3.53 s -> 1.92 s (-46%); half of the recent videos are at 1.87 s to 2.04 s (2.91 s to 4.17 s before)
- 100% of the recent videos open with on-screen hook text in the first second (33% before)
- transitions: whip +21 pts (4% -> 25%), hard cut -20 pts (80% -> 61%)
candidate mine_edit: novel, novelty 0.37, saturation 0.63
- closest: dec_00 (0.66), dec_02 (0.62), dec_08 (0.62)
```

- **drifting**: the habit moved by more than chance explains, and a number by at least 5% (3 points for a share). **saturated**: it moved, and the recent videos now nearly all do it the same way, a sign of a worn-out format. **stable**: no shift found, but a small set can miss one. **inconclusive**: it may have moved (a median by 25% or 10 points, a share of the videos by 50 points), but chance could explain it, or too few videos have it at all.
- **Drift** runs from 0 (what two random halves of the same videos would show) to 1 (the two sets do not overlap). Every video counts once, and testing 12 features at a time is corrected for.
- **Transitions and effects** are compared by their share of the cuts or effects and by the share of videos that use them; the table shows whichever moved more clearly. `has_music` and `has_drop` under `patterns` tell when a habit is gone altogether.
- **`--candidate`** scores the novelty of one edit from 0 (a copy of what is out there) to 1 (nothing like it) by its three most similar recent videos. A mean similarity of 0.80 or more is `saturated`, from 5 recent videos on. Otherwise it takes 9: the edit is `novel` or `saturated` if it is among the 10% least or most similar when it and the recent videos are ranked together.
- **Use enough videos.** Under 5 a side nothing gets a verdict. 5 a side reveal only near-complete changes; aim for 20.

It works on the `.edit.json` files alone: no video, GPU or network needed. You get the table above, an HTML report with one dot per video (`drift.report.html`) and `drift.json`:

| Key in `drift.json` | What it holds |
|---|---|
| `overall` | mean `drift`, `status`, and the names of the features by status |
| `features` | per feature: `status`, `drift`, `distance`, `p_value`, `q_value`, a `summary` in words, and either the median, quartiles, every video's value and the `size` of the change, or the share of each transition, effect or pattern (`shares`; `basis` says whether the share of the cuts or of the videos moved) |
| `baseline`, `recent` | the `videos` that counted, and their mean `similarity` to each other |
| `candidate` | `verdict`, `novelty`, `saturation`, the `nearest` recent videos, and what is unusual about it (`numbers`, `kinds`) |
| `warnings` | small sets, skipped files, repeated videos, sets analysed with different settings |

From Python: `editast.drift.compare_cohorts(baseline, recent, candidate)` takes `(name, edit)` pairs and returns the same report. `DriftReport.model_json_schema()` describes every key.

### 🐍 Use it from Python

```python
from editast.pipeline import analyze

result = analyze("viral.mp4")
edit = result.edit

if edit.music:
    print(f"{edit.music.bpm:.1f} BPM")
for pattern in edit.patterns:
    print(pattern.description)   # e.g. "In the drop, the edit cuts every beat ..."
```

### 🤖 Use it from an AI agent

The repository contains an [Agent Skill](https://agentskills.io) that teaches coding agents such as Claude Code, Codex and Cursor to use `editast`:

```bash
npx skills add Pranav-Conova/video-reverse-engineer
```

Or copy the folder `skills/editast` to your agent's skills folder (`~/.claude/skills/` for Claude Code). Then ask in plain words: *"How is this Short edited?"*, *"Cut my clips like this video, on this song"* or *"What do these ten edits have in common?"*

## ⚙️ How it works

```mermaid
flowchart LR
    A[Video file or URL] --> B[Ingest<br/>frames @320px CFR + mono audio]
    B --> S[shots<br/>cuts & transitions]
    B --> M[motion<br/>zoom · pan · rotate · shake]
    B --> T[timefx<br/>speed ramps · freeze]
    B --> L[look<br/>grade · flash · RGB split]
    B --> X[text<br/>OCR captions]
    B --> U[audio<br/>BPM · beats · drops]
    S & M & T & L & X & U --> C[Build<br/>sections · beat alignment · patterns · stats]
    C --> D[Edit AST]
    D --> E[JSON · EditScript · HTML report · tree]
    D --> R[Render<br/>your clips + your music → new MP4]
```

1. **Ingest**: decode once at analysis resolution (long side 320 px) at a constant frame rate, plus mono audio. ffmpeg comes bundled via `imageio-ffmpeg`.
2. **Analyzers**, each producing AST fragments:
   - `shots`: cuts and transitions (adaptive thresholds, flash, fade and dissolve detection)
   - `motion`: per-frame similarity transforms (feature tracking + RANSAC) giving zoom, pan, rotate and shake, with fitted easing curves
   - `timefx`: speed ramps, slow motion and freeze frames
   - `look`: colour grade, B&W, in-shot flashes, blur, invert, RGB split, letterbox
   - `text`: caption detection and tracking, with OCR via RapidOCR (offline)
   - `audio`: tempo, dynamic-programming beat tracking, downbeats, drops and sections (numpy/scipy only)
3. **Build**: sections, beat alignment, source-clip grouping, pattern inference and stats.
4. **Fit and render** (the inverse direction): fit an AST to a song you pick, then apply it as a template to your own clips. Fitting follows the song's detected beats, so cuts stay on the beat, and starts the song where the template's drop lands on a drop of the song. Given several templates, `fit` ranks them by how well each fits the song.
5. **Bench**: generate synthetic edits with a *known* AST, render them, analyze them, and score recovered vs. true AST.

No GPU, no cloud API, no API keys. A 52 s trailer is fully analyzed in about **25 s on a laptop CPU**.

See [PLAN.md](https://github.com/Pranav-Conova/video-reverse-engineer/blob/main/PLAN.md) for the architecture and module contracts, and `editast/ast/nodes.py` for the AST definition.

## 📏 Accuracy

Video Reverse Engineer ships with its own benchmark: it generates edits with a known ground-truth AST, renders them, reverse-engineers them, and scores the result.

| Benchmark | Overall | Cuts F1 | Transitions | Effects F1 | Beats F | Text F1 | B&W |
|---|---|---|---|---|---|---|---|
| Synthetic, seeds 100–107 (held out from tuning) | **0.994** | 0.995 | 1.000 | 0.982 | 0.988 | 1.000 | 1.000 |
| Synthetic, seeds 0–3 | 0.999 | 1.000 | 1.000 | 1.000 | 0.993 | 1.000 | 1.000 |

**On real video:** on the [Sintel trailer](https://durian.blender.org/) (CC-BY Blender Foundation, 52 s), shot boundaries score **precision 0.95 and recall 1.00** against hand labels (`tests/data/sintel_trailer_boundaries.json`), including fades through black and white, title cards and long dissolves. Its single real slow-motion shot (0.48x) is found with no false speed effects, and its 11-line end credits are read with correct word spacing.

<details>
<summary><b>Known limits</b> (we'd rather tell you than have you find out)</summary>

- About a quarter of speed ramps are missed on the synthetic benchmark; speed is tuned for precision over recall.
- Long dissolves are found, but their start is placed late.
- A dissolve into a title card is reported as a cut.
- On the 10 YouTube car edits, spot checks found three issues: static-noise glitch transitions are split into many tiny shots, the beat tracker can lock onto off-beats, and text in the footage (such as licence plates) can be reported as an overlay.

</details>

## 📦 Install

Requires Python 3.10+ (the `ocr` extra needs Python 3.10–3.12 until RapidOCR ships 3.13 wheels).

```bash
pip install "editast[ocr,fetch]"
```

Or from source, to hack on it:

```bash
git clone https://github.com/Pranav-Conova/video-reverse-engineer.git
cd video-reverse-engineer
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -e ".[ocr,fetch,dev]"
```

| Extra | Adds |
|---|---|
| `ocr` | Caption and text reading (RapidOCR, offline) |
| `fetch` | Download from URLs (yt-dlp) |
| `dev` | pytest |

Downloading from YouTube also needs [Deno](https://deno.com/) or [Node.js](https://nodejs.org/) on the PATH: yt-dlp uses it to solve YouTube's signature challenges.

### Docker

Try the tool without setting up Python. ffmpeg comes bundled and Node.js is included for YouTube downloads:

```bash
docker build -t editast .
docker run --rm -v "$PWD:/work" --user "$(id -u):$(id -g)" editast analyze clip.mp4 -o out
```

The current folder is mounted at `/work`, the container's working directory, so paths are relative to it. `--user` makes the output files yours instead of root's. On Windows PowerShell, use `-v "${PWD}:/work"` and leave out `--user`.

### Low memory

On a small server, set `EDITAST_FFMPEG_THREADS=1`. ffmpeg then buffers fewer frames while it decodes and encodes, which needs less memory but makes rendering slower.

## 🎯 Who is this for?

- **Video editors and creators** who want to learn the exact structure of edits that perform.
- **Social media and growth teams** studying what top-performing short-form content does differently.
- **Researchers** in video understanding, computational editing and music–video synchronization.
- **Developers** building auto-editing, template or "make it look like this" features.

## 🗺️ Roadmap

- [ ] Better speed-ramp recall
- [ ] Glitch transitions detected as one transition, not many tiny shots
- [ ] Off-beat lock detection in the beat tracker
- [ ] Separate scene text (licence plates, signs) from editor overlays
- [x] Export to editing apps: FCPXML and EDL (`editast export`)
- [ ] CapCut project export
- [ ] Hosted web demo: paste a link, get the report

Have an idea? [Open an issue](https://github.com/Pranav-Conova/video-reverse-engineer/issues).

## 🤝 Contributing

Contributions are welcome, especially new analyzers, better accuracy on real-world edits, and new example datasets. New here? The pinned [start-here issue](https://github.com/Pranav-Conova/video-reverse-engineer/issues/25) lists tasks from no-code to bigger. Then read [CONTRIBUTING.md](https://github.com/Pranav-Conova/video-reverse-engineer/blob/main/CONTRIBUTING.md) and the [good first issues](https://github.com/Pranav-Conova/video-reverse-engineer/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22). Questions and show-and-tell go in [Discussions](https://github.com/Pranav-Conova/video-reverse-engineer/discussions).

```bash
python -m pytest                                  # 396 tests
EDITAST_REAL_TESTS=1 python -m pytest -k sintel   # also score the real Sintel trailer (downloads ~4 MB)
editast bench --n 5                               # check your change against the benchmark
```

If you change an analyzer, please include the `editast bench` scores before and after in your pull request.

## ❓ FAQ

### How do I find out how a viral TikTok, Reel or Short was edited?

Run `editast analyze "<video URL>"`. Video Reverse Engineer downloads the video and writes a timestamped list of every cut, transition and effect, the song's BPM and beat grid, where the drop is, and the rules the edit follows (for example "cuts every beat after the drop"). Open the `.report.html` file to see it on an interactive timeline.

### Can it detect beat-synced cuts and the BPM of the music?

Yes. The audio analyzer measures tempo (BPM), beats, downbeats, onsets, drops and energy sections, and every shot records whether it starts on a beat and how many beats long it is. On 10 viral YouTube car edits, 73–97% of cuts landed on a beat where the beat grid was reliable.

### How do I copy a video edit and use it with my own footage and music?

Analyze the edit, then render it with your clips: `editast render viral.edit.json --clips my_footage/ --music my_song.mp3 --fit -o mine.mp4`. `--fit` moves every cut and effect onto your song's beats and lines up the drops. To choose which edit suits a song, run `editast fit my_song.mp3 <folder of edits>`.

### How do I make my own music for an edit?

`editast midi viral.edit.json` writes the edit as a MIDI file that music programs can open: the tempo and bars follow the beats of the edit, markers name its sections and the drop, and every cut, transition, effect and text is a drum hit at its exact time. With `--steady` the file has one steady tempo from the first beat on instead, which is easier to write to. The command prints that tempo: set it by hand if your program only reads the first tempo of a file, which covers the time before the first beat. Write a track that hits the same moments, then put it under your version with `editast render viral.edit.json --clips my_footage/ --music my_track.wav -o mine.mp4`.

### Can I make a CapCut-style template from any video?

Yes, that is what `analyze` followed by `render` does. `editast analyze` turns the edit into an Edit AST, which works as a template: `editast render` keeps its cuts, transitions, zooms and beat timing and fills it with your clips and your song. It renders an MP4 directly; it does not create a project file for the CapCut app. To finish the edit in DaVinci Resolve, Final Cut or Premiere instead, `editast export` writes it as an FCPXML or EDL timeline.

### How do I A/B test an edit?

Is the opening too long? Do the transitions help at all? `vary` writes copies of an edit that each change exactly **one** editing decision, so you can post them against each other, for example as Instagram [trial reels](https://about.fb.com/news/2024/12/trial-reels-try-content-non-followers/) or in an ad split test:

```bash
editast vary out/viral/viral.edit.json                                # all variants -> ./out/vary
editast vary out/viral/viral.edit.json --only hook-short no-text      # or just some
editast render out/vary/viral.hook-short.edit.json --clips my_footage/ --music my_song.mp3 --fit -o hook_short.mp4
```

| Variant | The one thing that changes |
|---|---|
| `hook-short`, `hook-long` | The opening shot is about half / twice as long, by whole beats. What is inside it (text, zooms) is squeezed or stretched with it; everything after it keeps its place in the song. |
| `drop-early` | Whole shots leave the build, so the drop comes sooner. |
| `hard-cuts` | Every styled transition is a hard cut. |
| `no-effects` | The same cuts without zooms, flashes, speed changes and other effects. |
| `no-text` | No on-screen text. |

`vary` also writes the edit itself as `viral.original.edit.json`. Render that one and the variants with the same clips, song and options. Every shot that did not change then shows the same part of the same clip in all of them. With `--fit`, check that `render` names the same drop of the song for each version: a longer opening needs more music before the drop. If it warns that the start of a variant is cut, the song's drop comes too early for the test: take another song. `vary` sets up a fair comparison; it does not predict which version wins.

### Can I use it just for scene detection, beat sync or BPM detection?

Yes. The analyzers work on their own from the command line or Python: shot and scene boundaries with the transition type, the soundtrack's BPM, beat grid, downbeats and drops, and whether each cut lands on a beat. `editast show <file> --format summary` prints just the overview.

### What effects and transitions can it recognise?

Transitions: cut, flash, fade, dissolve, whip, zoom, spin and glitch. In-shot effects: zoom, pan, rotate, shake, speed ramp, freeze frame, flash, blur, invert and RGB split. It also reads burned-in captions and on-screen text with OCR, and detects black-and-white, colour grade and letterboxing.

### Does it need a GPU, an internet connection or an API key?

No. Analysis runs on a normal laptop CPU, fully offline (internet is only needed to download a video from a URL). A 52-second trailer is analyzed in about 25 seconds.

### How accurate is it?

On its synthetic benchmark (held-out seeds) it scores **0.994 overall**, with cuts F1 0.995 and beats F 0.988. On the real Sintel trailer, shot boundaries score precision 0.95 and recall 1.00 against hand labels. Known limits are listed under [Accuracy](#-accuracy).

### How is it different from a scene-cut detector like PySceneDetect?

Scene-cut detectors find where shots change. Video Reverse Engineer also classifies the transition, measures camera motion and effects inside each shot, aligns everything to the music's beats, infers the patterns of the edit, and can render the edit again as a template with new footage and music.

### What is an Edit AST?

An Edit AST is a tree describing an edit: media info, music (BPM, beats, drops), a timeline of sections, shots, effects and transitions, text overlays, inferred patterns and stats. It is defined in [`editast/ast/nodes.py`](https://github.com/Pranav-Conova/video-reverse-engineer/blob/main/editast/ast/nodes.py), exported as JSON with a JSON Schema (`editast schema`), and printed as EditScript, a text form that round-trips losslessly.

### Can I use it from Python?

Yes: `from editast.pipeline import analyze`, then `analyze("video.mp4").edit` gives you the Edit AST as Pydantic models. See [Use it from Python](#-use-it-from-python).

## 📚 Cite this project

If you use Video Reverse Engineer in research, please cite it with the metadata in [`CITATION.cff`](https://github.com/Pranav-Conova/video-reverse-engineer/blob/main/CITATION.cff) (GitHub shows a "Cite this repository" button for it).

## ⚖️ A note on content

This tool analyzes the *structure* of an edit. The example folders contain only Edit ASTs, never the original videos, because those belong to their creators. Please respect creators' rights and platform terms when downloading and analyzing videos.

## 📄 License

[MIT](https://github.com/Pranav-Conova/video-reverse-engineer/tree/main/LICENSE) © 2026 Pranav T

## ⭐ Star history

If this project helped you understand an edit, a star helps other people find it.

[![Star History Chart](https://api.star-history.com/svg?repos=Pranav-Conova/video-reverse-engineer&type=Date)](https://star-history.com/#Pranav-Conova/video-reverse-engineer&Date)
