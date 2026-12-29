"""The shot list as a page: one card per clip, to tick off on a phone or on paper.

Self-contained like the edit report, whose colours it shares, and without any script.
Frames of the original video show what the edit file does not know: the subject, the
shot size, the light and the place.
"""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Mapping, Optional

import cv2

from editast.media import MediaError, fit_size, probe, read_frame
from editast.report.html import _CSS, _e
from editast.shotlist import Clip, ShotList, clock, facts, headline, need, notes

FRAME_LONG_SIDE = 480  # sharp on a phone and on paper, about 25 kB per clip

_PAGE_CSS = """
main{max-width:1000px}
header{margin-bottom:12px}
.sub{font-size:16px}
.clips{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,420px),1fr));gap:12px;align-items:start}
.clip{background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:12px;break-inside:avoid}
.clip img{display:block;width:100%;border-radius:8px;margin-bottom:10px}
.tall .framed{display:grid;grid-template-columns:minmax(0,34%) minmax(0,1fr);gap:0 12px}
.clip label{display:flex;align-items:center;gap:10px;font-size:18px;font-weight:600;cursor:pointer}
.clip input{width:24px;height:24px;margin:0;flex:none}
.clip p{margin:4px 0 0}
.when{color:var(--ink2)}
dl{margin:8px 0 0}
dt{font-size:12px;font-weight:600;color:var(--ink2)}
dd{margin:0 0 6px;overflow-wrap:anywhere}
.notes{margin:20px 0 0;padding-left:20px;color:var(--ink2)}
@page{size:A4;margin:12mm}
@media print{
:root:not([data-theme="light"]){color-scheme:light;--page:#fff;--surface:#fff;--ink:#000;--ink2:#333;--muted:#555;
--border:#aaa}
body{font-size:12px}
main{max-width:none;padding:0}
.clips{grid-template-columns:1fr 1fr;gap:8px}
.framed{display:grid;grid-template-columns:minmax(0,40%) minmax(0,1fr);gap:0 12px}
}
"""


def local_video(source: str) -> Optional[Path]:
    """The analysed video if it is a file on this computer: no URL, and no network path from a stranger's edit."""
    if not source or "://" in source or source.replace("\\", "/").startswith(("//", "/??/")):
        return None
    try:
        path = Path(source)
        return path if path.is_file() else None
    except (OSError, ValueError):
        return None


def clip_frames(shots: ShotList, video: Path) -> dict[int, str]:
    """A frame of ``video`` from the longest shot of every clip, as clip number -> base64 JPEG.

    Clips past the end of the video get none.
    """
    info = probe(video)
    if not info.has_video or min(info.width, info.height) <= 0:
        raise MediaError(f"no video stream in {video}")
    size = fit_size(info.width, info.height, FRAME_LONG_SIDE)
    frames = {}
    for clip in shots.clips:
        if clip.is_blip:
            continue
        try:
            frame = read_frame(video, clip.longest.frame_at, size)
        except MediaError:
            continue
        ok, jpeg = cv2.imencode(".jpg", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            frames[clip.number] = base64.b64encode(jpeg.tobytes()).decode("ascii")
    return frames


def _card(clip: Clip, frame: Optional[str]) -> str:
    longest = clip.longest
    image = (f'<img src="data:image/jpeg;base64,{frame}" '
             f'alt="The original video at {clock(longest.frame_at)}, in shot {longest.number}">' if frame else "")
    used = ", ".join(f"shot {s.number} at {clock(s.start)}" for s in clip.shots)
    rows = "".join(f"<dt>{_e(label)}</dt><dd>{_e(text)}</dd>" for label, text in facts(clip))
    return (f'<article class="clip{" framed" if frame else ""}">{image}<div>'
            f'<label><input type="checkbox"> Clip {clip.number}</label>'
            f'<p>Film {_e(need(clip))}</p><p class="when">For {_e(used)}</p><dl>{rows}</dl></div></article>')


def shotlist_html(shots: ShotList, title: str, frames: Optional[Mapping[int, str]] = None) -> str:
    """The page as an HTML string; ``frames`` comes from :func:`clip_frames`."""
    frames = frames or {}
    cards = "\n".join(_card(c, frames.get(c.number)) for c in shots.clips if not c.is_blip)
    hint = "" if frames else ('<p class="hint">To see a frame of the original video on every card, run the command '
                              "again with <code>--video FILE</code>.</p>")
    items = "".join(f"<li>{_e(note)}</li>" for note in notes(shots))
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Shot list: {_e(title)}</title>
<style>{_CSS}{_PAGE_CSS}</style>
</head>
<body>
<main>
<header>
<div class="eyebrow">editast · shot list</div>
<h1>{_e(title)}</h1>
<p class="sub">{_e(headline(shots))}</p>
{hint}
</header>
<section class="clips{' tall' if shots.frame.startswith('vertical') else ''}">
{cards}
</section>
<ul class="notes">{items}</ul>
</main>
</body>
</html>
"""
