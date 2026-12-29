---
name: editast
description: Reverse-engineers how a video was edited (cuts, transitions, zooms, speed ramps, flashes, captions, BPM, beats and drops) into a readable, timestamped Edit AST, and rebuilds that edit with other clips and music. Use when the user wants to know how a TikTok, Reel, Short, trailer or viral edit was made, copy or template an edit, find what several videos have in common, sync cuts to a song, or open an edit in DaVinci Resolve, Premiere or Final Cut.
license: MIT
compatibility: Requires Python 3.10+ and the editast package. Links need the fetch extra (yt-dlp); YouTube also needs Deno or Node.js.
---

# editast

`editast` watches a video and writes down every edit decision with its time. It runs offline on a CPU.

## Setup

```bash
editast --version || pip install "editast[ocr,fetch]"
```

`ocr` reads on-screen text and needs Python 3.10 to 3.12. On a newer Python install `"editast[fetch]"`: text boxes are then found but not read. Use a virtual environment if there is one.

## Pick the workflow

| The user wants | Run |
|---|---|
| How was this video edited? | `editast analyze VIDEO_OR_URL -o out/clip` |
| A look at an edit that is already analysed | `editast show clip.edit.json --format summary` |
| My clips in the style of that video | `analyze` it, then `editast render out/clip/clip.edit.json --clips footage/ --music song.mp3 --fit -o mine.mp4` |
| Which of these edits suits my song? | `editast fit song.mp3 edits/ -o out/fit`, then run the `render` command it prints |
| What do these videos have in common? | `editast batch videos/ -o out/batch` |
| How alike are two edits? | `editast compare a.edit.json b.edit.json` |
| The edit in Resolve or Final Cut | `editast export clip.edit.json` |
| The edit in Premiere | `editast export clip.edit.json --format edl` |

`editast --help` lists every command of the installed version; it can have more than this table. `editast COMMAND --help` lists the options.

## Read the result without flooding the context

`analyze` writes `<name>.edit.json`, `<name>.edit` and `<name>.report.html`. The JSON of one 30 to 60 s video is over 100 KB, so **do not read it whole**. Go only as deep as the question needs:

1. `editast show X.edit.json --format summary`: tempo, pacing, effects and patterns in about 10 lines. Start here.
2. `editast show X.edit.json --format tree`: every shot with its effects (5 to 10 KB).
3. `editast show X.edit.json --format compact`: exact times and values (10 to 15 KB).
4. A question about details: ask the file with a few lines of Python.

```python
from editast.ast import Edit

edit = Edit.load("out/clip/clip.edit.json")
for shot in edit.shots():
    print(shot.id, shot.start, shot.end, shot.on_beat, [effect.type for effect in shot.effects])
for pattern in edit.patterns:
    print(pattern.description)  # e.g. "In the drop, the edit cuts every beat ..."
```

`patterns` are the rules behind the edit. Lead with them when you explain a video, then give the times that show them. Point the user to `<name>.report.html` for an interactive timeline.

## Change an edit

`<name>.edit` holds the same edit as text (EditScript), without loss. To change a transition, a time or an effect:

1. Copy the `.edit` file and edit the copy.
2. Check it with `editast show copy.edit --format summary`. An error names the line, the column and the allowed values.
3. `editast render copy.edit --clips footage/ -o mine.mp4`

Keep the shots contiguous: when one shot ends later, the next has to start later.

## What to tell the user

- **Confidence.** `conf` is the analyzer's own confidence, from 0 to 1. Say so when an answer rests on a low one.
- **Known weak spots.** About a quarter of speed ramps are missed. Glitch transitions can show up as many tiny shots. The beat grid can sit half a beat off. Text in the footage, such as signs, can be listed as an overlay. If a result looks odd, check these before you explain it.
- **Only the start of long videos.** `analyze` stops after 300 s unless you set `--max-duration`, and it warns when it did.
- **What a render is.** `render` uses only the clips and music the user gives. It never copies the original's footage. Do not feed it the original video unless the user has the rights to it.
- **Time.** Analysis takes about 1 to 2 times the length of the video. Say so before you start a big `batch`.
