"""Command-line interface: ``editast <command> ...`` (also ``python -m editast``).

Commands
--------
``analyze SOURCE``      video file or URL -> ``<stem>.edit.json``, ``<stem>.edit`` (EditScript)
                        and ``<stem>.report.html``; prints the tree and a summary.
``xray EDIT``           play the video with its edit running underneath, in sync (MP4 for breakdowns and for checking).
``show FILE``           print a saved edit (``.json`` or ``.edit``) as tree / dsl / compact / json / summary.
``flashcheck VIDEO``    check a finished video for flashing above the photosensitivity limits; exit code 1 if over.
``render TEMPLATE``     replay an edit over your own clips (optionally retimed or fitted to new music).
``shotlist EDIT``       what to film to remake an edit: footage, camera and text per clip (optionally CSV and a page).
``fit SONG TEMPLATES``  fit analysed edits to a song (tempo, drop) and write the best one's AST.
``vary FILE``           variants of an edit for an A/B test, each with one editing decision changed.
``bench``               synthetic benchmark: generate edits with a known AST, analyse, score.
``compare A B``         structural similarity of two edits, or a full score with ``--truth`` (optionally ``--json``).
``schema``              JSON schema of the Edit AST.
``midi FILE``           write tempo, bars, sections and every decision as MIDI, to make music that fits the edit.
``fetch URL``           download a video with yt-dlp.
``batch INPUTS...``     analyse many videos and summarise what their edits have in common.
``retention FILE CSV``  which edit decision sits where viewers leave (YouTube retention export).
``export FILE``         write an edit as a timeline for editing apps (FCPXML, FCP 7 XML, OTIO or CMX 3600 EDL).
``drift``               which editing habits shifted, or saturated, between two sets of edits.

Optional parts (EditScript, reports, renderer, benchmark, analyzers) are
imported inside the commands that need them, so one broken module only
disables the commands or outputs that depend on it, with a clear message.
"""

from __future__ import annotations

import argparse
import glob
import importlib
import json
import logging
import math
import os
import sys
import time
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any, Callable, Optional, Sequence

import numpy as np
from rich import box
from rich.console import Console
from rich.markup import escape
from rich.table import Table
from rich.text import Text

from editast import __version__
from editast.ast.nodes import Edit
from editast.context import AnalysisConfig

if TYPE_CHECKING:
    from editast.pipeline import AnalysisResult

VIDEO_EXTENSIONS = frozenset({".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi"})
# bench table column -> path into an evaluate.compare() report (F1 / accuracy scores)
BENCH_METRICS: dict[str, tuple[str, ...]] = {
    "overall": ("overall",),
    "cuts": ("cuts", "f1"),
    "trans": ("transitions", "accuracy"),
    "effects": ("effects", "f1"),
    "beats": ("music", "beat_f"),
    "text": ("text", "f1"),
    "b&w": ("look", "bw_accuracy"),
}


class CliError(Exception):
    """A user-facing error: printed without a traceback, exit code 1."""


# =========================================================================== helpers


def _require(module: str, purpose: str) -> ModuleType:
    """Import an optional module or explain which feature is unavailable."""
    try:
        return importlib.import_module(module)
    except Exception as exc:
        raise CliError(f"{purpose} is unavailable: could not import {module} ({type(exc).__name__}: {exc})") from exc


def _stem(path: Path) -> str:
    """``clip.mp4`` -> ``clip``; ``clip.edit.json`` -> ``clip``."""
    name = path.name
    for suffix in (".edit.json", ".truth.json", ".json", ".edit"):
        if name.lower().endswith(suffix):
            return name[: -len(suffix)] or name
    return path.stem


def _template_names(paths: Sequence[Path]) -> list[str]:
    """Display name for each template path.

    The file stem, unless two paths share it (``x/viral.edit.json`` and
    ``y/viral.edit.json``): those get the shortest distinguishing path suffix
    (``x/viral``, ``y/viral``) so rows in a ranking can be told apart.
    """
    stems = [_stem(path) for path in paths]
    names = list(stems)
    groups: dict[str, list[int]] = {}
    for i, stem in enumerate(stems):
        groups.setdefault(stem, []).append(i)

    def suffix(path: Path, depth: int) -> str:
        parts = [*path.parent.parts, _stem(path)]
        tail = parts[-depth:]
        return "/" + "/".join(tail[1:]) if tail[0] == "/" else "/".join(tail)

    for indexes in groups.values():
        if len(indexes) == 1:
            continue
        chosen: Optional[list[str]] = None
        max_depth = max(len(paths[i].parent.parts) + 1 for i in indexes)
        for depth in range(2, max_depth + 1):
            cand = [suffix(paths[i], depth) for i in indexes]
            if len(set(cand)) == len(cand):
                chosen = cand
                break
        if chosen is None:  # same folder and stem (differing extension, or repeated)
            chosen = [str(paths[i]) for i in indexes]
        for i, name in zip(indexes, chosen):
            names[i] = name
    seen: dict[str, int] = {}
    for i, name in enumerate(names):
        seen[name] = seen.get(name, 0) + 1
        if seen[name] > 1:
            names[i] = f"{name} ({seen[name]})"
    return names


def _load_edit(path_like: str) -> Edit:
    path = Path(path_like)
    if not path.is_file():
        raise CliError(f"no such file: {path}")
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json" or text.lstrip().startswith("{"):
        try:
            return Edit.from_json(text)
        except ValueError as exc:
            raise CliError(f"{path} is not a valid Edit JSON file: {exc}") from exc
    parser = _require("editast.lang.parser", "reading EditScript (.edit) files")
    return parser.parse_dsl(text)


def _collect_videos(paths: Sequence[str]) -> list[Path]:
    """Video files from file and folder arguments (folders are not searched recursively)."""
    out: list[Path] = []
    for item in paths:
        p = Path(item)
        if p.is_dir():
            out += sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() in VIDEO_EXTENSIONS)
        elif p.is_file():
            out.append(p)
        else:
            raise CliError(f"no such file or folder: {p}")
    return out


def _parse_size(value: str) -> tuple[int, int]:
    try:
        w, h = (int(v) for v in value.lower().split("x"))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected WIDTHxHEIGHT, e.g. 1080x1920, got {value!r}") from exc
    if w <= 0 or h <= 0:
        raise argparse.ArgumentTypeError("width and height must be positive")
    return w, h


def _positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected a positive integer") from exc
    if number <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def _positive_float(value: str) -> float:
    try:
        number = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected a finite positive number") from exc
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("expected a finite positive number")
    return number


def _config(args: argparse.Namespace) -> AnalysisConfig:
    cfg = AnalysisConfig(analysis_long_side=args.long_side, target_fps=args.fps, max_duration=args.max_duration,
                         ocr=not args.no_ocr)
    cfg.enabled.update({"text": not args.no_text, "audio": not args.no_audio})
    return cfg


def _metric(report: dict[str, Any], path: tuple[str, ...]) -> Optional[float]:
    value: Any = report
    for key in path:
        if not isinstance(value, dict) or value.get(key) is None:
            return None
        value = value[key]
    return float(value) if isinstance(value, (int, float)) else None


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"not JSON serialisable: {type(obj).__name__}")


def _write_json(path: Path, data: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=_json_default, ensure_ascii=False), encoding="utf-8")
    return path


class _Ui:
    """Console output: results on stdout, progress / warnings / errors on stderr."""

    def __init__(self, quiet: bool = False) -> None:
        self.out = Console(highlight=False)
        self.err = Console(stderr=True, highlight=False)
        self.quiet = quiet

    def info(self, message: str) -> None:
        if not self.quiet:
            self.err.print(Text(message, style="dim"))

    def warn(self, message: str) -> None:
        self.err.print(Text.assemble(("warning: ", "bold yellow"), message))

    def progress(self, label: str) -> Callable[[str], None]:
        return lambda msg: self.info(f"  {label}: {msg}")


# =========================================================================== commands


def cmd_analyze(args: argparse.Namespace, ui: _Ui) -> int:
    from editast.pipeline import analyze

    result = analyze(args.source, _config(args), progress=None if args.quiet else ui.progress("analyze"))
    stem = _stem(Path(result.ctx.path))
    out_dir = Path(args.output) if args.output else Path("out") / stem
    written = _write_outputs(result, out_dir, stem, ui)
    for warning in result.warnings:
        ui.warn(warning)
    edit = result.edit
    if not args.quiet:
        try:
            tree = importlib.import_module("editast.report.tree")
            tree.print_tree(edit, console=ui.out)
            ui.out.print(Text(tree.summary_text(edit)), soft_wrap=True)
        except Exception as exc:
            ui.warn(f"tree view unavailable (editast.report.tree: {type(exc).__name__}: {exc})")
            ui.out.print(Text(_fallback_summary(edit)), soft_wrap=True)
        timings = ", ".join(f"{k} {v:.1f}s" for k, v in result.timings.items())
        ui.info(f"timings: {timings}")
    for path in written:
        ui.out.print(Text(f"wrote {path}"))
    return 0


def _write_outputs(result: "AnalysisResult", out_dir: Path, stem: str, ui: _Ui) -> list[Path]:
    """``<stem>.edit.json`` always; EditScript and HTML report when those modules work."""
    from editast.pipeline import signals_for_report

    edit = result.edit
    written = [edit.save(out_dir / f"{stem}.edit.json")]
    dsl_path = out_dir / f"{stem}.edit"
    try:
        printer = _require("editast.lang.printer", "EditScript output")
        dsl_path.write_text(printer.to_dsl(edit), encoding="utf-8")
        written.append(dsl_path)
    except Exception as exc:
        ui.warn(f"skipped {dsl_path.name}: {_reason(exc)}")
    html_path = out_dir / f"{stem}.report.html"
    try:
        html = _require("editast.report.html", "the HTML report")
        written.append(Path(html.write_report(edit, html_path, ctx=result.ctx, signals=signals_for_report(result))))
    except Exception as exc:
        ui.warn(f"skipped {html_path.name}: {_reason(exc)}")
    return written


def _reason(exc: Exception) -> str:
    return str(exc) if isinstance(exc, CliError) else f"{type(exc).__name__}: {exc}"


def _fallback_summary(edit: Edit) -> str:
    """Minimal plain-text summary used when editast.report.tree is unavailable."""
    st = edit.stats
    lines = [f"{edit.media.source}: {edit.media.duration:.1f} s, {len(edit.shots())} shots"]
    if edit.music is not None and edit.music.bpm:
        lines.append(f"music: {edit.music.bpm:.1f} BPM, {len(edit.music.drops)} drop(s)")
    if st is not None:
        lines.append(f"pace: {st.cuts_per_minute:.0f} cuts/min, mean shot {st.mean_shot_duration:.2f} s")
    lines.append("sections: " + " > ".join(f"{s.role} ({s.start:.1f}-{s.end:.1f}s)" for s in edit.timeline.sections))
    lines += [f"pattern: {p.description}" for p in edit.patterns]
    return "\n".join(lines)


def _video_of(edit: Edit, given: Optional[str]) -> Path:
    """The video an edit belongs to: ``--video``, or the local file it was analysed from."""
    if given:
        if not Path(given).is_file():
            raise CliError(f"no such video file: {given}")
        return Path(given)
    source = edit.media.source
    # An edit can come from a stranger: opening a network path (//server, /??/UNC/server) would contact their server.
    if source and not source.replace("\\", "/").startswith(("//", "/??/")) and Path(source).is_file():
        return Path(source)
    raise CliError(f"cannot find the video of this edit ({source or 'its source is not recorded'}); "
                   "give the file with --video")


def cmd_xray(args: argparse.Namespace, ui: _Ui) -> int:
    from editast.media import MediaError, probe

    xray = _require("editast.xray", "the X-ray video")
    file = Path(args.edit)
    edit = _load_edit(args.edit)
    video = _video_of(edit, args.video)
    out = Path(args.output) if args.output else Path("out") / f"{_stem(file)}.xray.mp4"
    _check_output(out, [("edit", file), ("video", video)])
    if out.suffix.lower() != ".mp4":
        raise CliError(f"-o {out}: the X-ray is an MP4 video, so the name must end in .mp4")
    try:
        length = probe(video).duration
        if length and abs(length - edit.media.duration) > max(0.5, 0.02 * length):
            ui.warn(f"the edit is {edit.media.duration:.1f} s long and the video {length:.1f} s: either only a part "
                    "was analysed, or they do not belong together")
        path = xray.render_xray(edit, video, out, size=args.size, progress=ui.progress("xray"))
    except (MediaError, ValueError) as exc:
        raise CliError(str(exc).splitlines()[0].rstrip(":")) from exc
    ui.out.print(Text(f"wrote {path}"))
    return 0


def cmd_show(args: argparse.Namespace, ui: _Ui) -> int:
    edit = _load_edit(args.file)
    fmt = args.format
    if fmt == "json":
        sys.stdout.write(edit.to_json() + "\n")
    elif fmt in ("dsl", "compact"):
        printer = _require("editast.lang.printer", "EditScript output")
        text = printer.to_dsl(edit, compact=fmt == "compact")
        sys.stdout.write(text if text.endswith("\n") else text + "\n")
    elif fmt == "summary":
        tree = _require("editast.report.tree", "the summary view")
        ui.out.print(Text(tree.summary_text(edit)), soft_wrap=True)
    else:
        tree = _require("editast.report.tree", "the tree view")
        tree.print_tree(edit, console=ui.out)
    return 0


def cmd_flashcheck(args: argparse.Namespace, ui: _Ui) -> int:
    from editast.media import MediaError

    flashes = _require("editast.flashes", "the flash check")
    video = Path(args.video)
    if not video.is_file():
        raise CliError(f"no such video file: {video}")
    edit = _load_edit(args.edit) if args.edit else None
    try:
        report = flashes.check_flashes(video, edit)
    except MediaError as exc:
        raise CliError(str(exc).splitlines()[0].rstrip(":")) from exc
    ui.out.print(Text(f"{report.source}: {report.duration:.1f} s, {report.frames} frames at {report.fps:g} fps"))
    styles = {"over_limit": "bold red", "extended": "yellow"}
    for i, line in enumerate(flashes.summary_lines(report)):
        ui.out.print(Text(line, style=styles.get(report.verdict, "") if i == 0 else ""), soft_wrap=True)
    for warning in report.warnings:
        ui.warn(warning)
    if args.output:
        path = Path(args.output) / f"{_stem(video)}.flashes.json"
        ui.out.print(Text(f"wrote {_write_json(path, report.model_dump(mode='json'))}"))
    return 1 if report.verdict == "over_limit" else 0


def _same_file(a: Path, b: Path) -> bool:
    """True when ``a`` and ``b`` name one file (also through links, or case on Windows)."""
    try:
        if a.exists() and b.exists():
            return os.path.samefile(a, b)
    except OSError:
        pass
    return os.path.normcase(a.resolve()) == os.path.normcase(b.resolve())


def _check_output(out: Path, inputs: Sequence[tuple[str, Path]]) -> None:
    """Refuse an output path that would overwrite one of the command's inputs (#27)."""
    for role, path in inputs:
        if _same_file(out, path):
            raise CliError(f"-o {out} is the {role} {path}; choose another output path")


def cmd_render(args: argparse.Namespace, ui: _Ui) -> int:
    compiler = _require("editast.render.compiler", "rendering")
    edit = _load_edit(args.template)
    clips = _collect_videos(args.clips)
    if not clips:
        raise CliError("no video clips found in --clips")
    music = Path(args.music) if args.music else None
    if music is not None and not music.is_file():
        raise CliError(f"no such music file: {music}")
    if (args.retime or args.fit) and music is None:
        raise CliError(f"{'--fit' if args.fit else '--retime'} needs --music")
    music_start = args.music_start
    if music_start is not None and music is None:
        raise CliError("--music-start needs --music")
    out = Path(args.output) if args.output else Path("out") / f"{_stem(Path(args.template))}.render.mp4"
    _check_output(out, [("template", Path(args.template)), *(("clip", c) for c in clips),
                        *([("music", music)] if music is not None else [])])
    if args.fit:
        if music_start is not None:
            ui.warn(f"--fit sets its own music start, so --music-start {music_start:g} is ignored")
        fitted = _fit_one(edit, _song(music), _stem(Path(args.template)), ui)
        edit, music_start = fitted.edit, fitted.song_start
        if edit.provenance.get("vary") and fitted.trimmed > 0:
            ui.warn("this edit is a test variant and its start is cut, so it may open just like the others: "
                    "take a song whose drop comes later")
    elif args.retime:
        song = _song(music).music
        offset = song.beat_offset if song.beat_offset is not None else (song.beats[0] if song.beats else 0.0)
        old = edit.music.bpm if edit.music is not None else None
        ui.info(f"retiming {f'{old:.1f}' if old else 'the edit'} -> {song.bpm:.1f} BPM (first beat {offset:.2f} s)")
        edit = compiler.retime_edit(edit, float(song.bpm), float(offset))
    if music_start is None:
        music_start = 0.0
    sources = _require("editast.render.sources", "rendering")
    if edit.provenance.get("footage") and sources.base_footage(edit) is None:
        ui.warn("the shots of this variant were changed since `editast vary` made it, "
                "so they may show other footage than in the original")
    path = compiler.render_edit(edit, clips, out, music=music, size=args.size, fps=args.fps,
                                progress=ui.progress("render"), music_start=music_start)
    ui.out.print(Text(f"wrote {path}"))
    return 0


def cmd_shotlist(args: argparse.Namespace, ui: _Ui) -> int:
    shotlist = _require("editast.shotlist", "the shot list")
    edit = _load_edit(args.file)
    video = Path(args.video) if args.video else None
    if video is not None and not video.is_file():
        raise CliError(f"no such video: {video}")
    shots = shotlist.shot_list(edit)
    if not shots.clips:
        raise CliError("the edit has no shots, so there is nothing to film")
    for line in shotlist.summary_lines(shots, width=max(40, min(ui.out.width, 100))):
        ui.out.print(Text(line), soft_wrap=True)
    if not args.output:
        if video is not None:
            ui.warn("--video only adds frames to the page: use it with -o OUT_DIR")
        return 0
    name, out_dir = _stem(Path(args.file)), Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    table = out_dir / f"{name}.shotlist.csv"
    table.write_text(shotlist.to_csv(shots), encoding="utf-8", newline="")
    ui.out.print(Text(f"wrote {table}"))
    page = _require("editast.report.shotlist", "the shot list page")
    frames: dict[int, str] = {}
    source = video or page.local_video(edit.media.source)
    if source is not None:
        try:
            frames = page.clip_frames(shots, source)
        except Exception as exc:
            ui.warn(f"no frames on the page: {_reason(exc)}")
        else:
            missing = sum(not c.is_blip for c in shots.clips) - len(frames)
            if missing:
                ui.warn(f"{source} ends before the edit does: {missing} clip(s) have no frame. Is it the right video?")
    path = out_dir / f"{name}.shotlist.html"
    path.write_text(page.shotlist_html(shots, name, frames), encoding="utf-8")
    ui.out.print(Text(f"wrote {path}"))
    return 0


def _song(music: Path) -> Any:
    """The song's music analysis (an :class:`editast.fit.Song`)."""
    fit = _require("editast.fit", "music analysis")
    try:
        return fit.analyze_song(music)
    except ValueError as exc:
        raise CliError(str(exc)) from exc


def _fit_one(edit: Edit, song: Any, name: str, ui: _Ui) -> Any:
    fit = _require("editast.fit", "music fitting")
    try:
        fitted = fit.fit_edit(edit, song, name)
    except ValueError as exc:
        raise CliError(str(exc)) from exc
    _report_fit(fitted, song, ui)
    return fitted


def _report_fit(fitted: Any, song: Any, ui: _Ui) -> None:
    m = song.music
    drops = ", ".join(f"{d.time:.1f} s" for d in m.drops) or "none"
    ui.info(f"song: {m.bpm:.1f} BPM, {song.duration:.1f} s, drops at {drops}")
    where = f"its drop on the song's drop at {fitted.drop:.2f} s" if fitted.drop is not None else "no drop aligned"
    ui.info(f"fitted {fitted.template or 'the template'} at {fitted.tempo:.1f} BPM from {fitted.song_start:.2f} s "
            f"into the song, {where}")
    for note in fitted.notes:
        ui.warn(note)


def cmd_fit(args: argparse.Namespace, ui: _Ui) -> int:
    fit = _require("editast.fit", "music fitting")
    music = Path(args.song)
    if not music.is_file():
        raise CliError(f"no such music file: {music}")
    paths = _collect_edits(args.templates)
    templates = [(name, _load_edit(str(path))) for name, path in zip(_template_names(paths), paths)]
    if not templates:
        raise CliError("no edit files (.edit.json or .edit) in the templates given")
    song = _song(music)
    fits = fit.best_fit(templates, song)
    if not fits:
        raise CliError("none of the templates has a tempo to fit")
    table = Table(box=box.SIMPLE, title=f"Templates fitted to {music.name}")
    for col in ("template", "cost", "BPM", "song from", "drop", "trimmed", "past song end"):
        table.add_column(col, justify="left" if col == "template" else "right", no_wrap=True)
    for f in fits[: args.top]:
        table.add_row(escape(f.template), f"{f.cost:.2f}", f"{f.template_bpm:.0f} -> {f.tempo:.0f}",
                      f"{f.song_start:.2f} s", f"{f.drop:.2f} s" if f.drop is not None else "-",
                      f"{f.trimmed:.2f} s", f"{f.overrun:.2f} s")
    ui.out.print(table)
    best = fits[0]
    _report_fit(best, song, ui)
    stem = f"{_stem(music)}.{_stem(Path(best.template)) if best.template else 'template'}"
    out_dir = Path(args.output) if args.output else Path("out") / "fit"
    written = [best.edit.save(out_dir / f"{stem}.edit.json")]
    try:
        printer = _require("editast.lang.printer", "EditScript output")
        dsl = out_dir / f"{stem}.edit"
        dsl.write_text(printer.to_dsl(best.edit), encoding="utf-8")
        written.append(dsl)
    except Exception as exc:
        ui.warn(f"skipped {stem}.edit: {_reason(exc)}")
    try:
        html = _require("editast.report.html", "the HTML report")
        written.append(Path(html.write_report(best.edit, out_dir / f"{stem}.report.html")))
    except Exception as exc:
        ui.warn(f"skipped {stem}.report.html: {_reason(exc)}")
    for path in written:
        ui.out.print(Text(f"wrote {path}"))
    ui.info(f"render it: editast render {written[0]} --clips YOUR_CLIPS --music {music} "
            f"--music-start {best.song_start:.2f}")
    return 0


def cmd_vary(args: argparse.Namespace, ui: _Ui) -> int:
    vary = _require("editast.vary", "test variants")
    source = Path(args.file)
    edit = _load_edit(args.file)
    try:
        variants = vary.make_variants(edit, args.only, base=source.name)
    except ValueError as exc:
        raise CliError(str(exc)) from exc
    out_dir = Path(args.output) if args.output else Path("out") / "vary"
    if any(v.edit is not None for v in variants):
        variants.insert(0, vary.original(edit, base=source.name))
    made = [(v.edit, out_dir / f"{_stem(source)}.{v.name}.edit.json") for v in variants if v.edit is not None]
    for _, path in made:
        _check_output(path, [("edit", source)])
    table = Table(box=box.SIMPLE, title=escape(f"Variants of {source.name} ({edit.media.duration:.1f} s)"))
    table.add_column("variant", no_wrap=True)
    table.add_column("what changed", overflow="fold")
    table.add_column("length", justify="right", no_wrap=True)
    for v in variants:
        if v.edit is None:
            table.add_row(v.name, Text(f"skipped: {v.skipped}", style="dim"), "-")
        else:
            table.add_row(v.name, Text(v.change), f"{v.edit.media.duration:.1f} s")
    ui.out.print(table)
    if not made:
        raise CliError(f"no variant to write for {source}")
    for variant, path in made:
        ui.out.print(Text(f"wrote {variant.save(path)}"), soft_wrap=True)
    song = " --music SONG --fit" if edit.music is not None and edit.music.bpm else ""
    ui.info(f"render each of them with the same clips{' and song' if song else ''}: "
            f"editast render {made[0][1]} --clips YOUR_CLIPS{song}")
    return 0


def _collect_edits(paths: Sequence[str]) -> list[Path]:
    """Edit files from file and folder arguments (folders: ``*.edit.json``, recursively)."""
    out: list[Path] = []
    for item in paths:
        p = Path(item)
        if p.is_dir():
            out += sorted(p.rglob("*.edit.json"))
        elif p.is_file():
            out.append(p)
        else:
            raise CliError(f"no such file or folder: {p}")
    return out


def cmd_bench(args: argparse.Namespace, ui: _Ui) -> int:
    from editast.pipeline import analyze

    generate = _require("editast.bench.generate", "the benchmark")
    evaluate = _require("editast.bench.evaluate", "the benchmark")
    out = Path(args.output)
    ui.info(f"generating {args.n} synthetic case(s) in {out / 'cases'}")
    cases = generate.generate_suite(out / "cases", n=args.n, seed=args.seed)
    config = _config(args)
    rows: list[dict[str, Any]] = []
    for i, (mp4, truth) in enumerate(cases, 1):
        ui.info(f"[{i}/{len(cases)}] analysing {mp4.name}")
        t0 = time.perf_counter()
        result = analyze(mp4, config, progress=None if args.quiet else ui.progress(mp4.stem))
        seconds = time.perf_counter() - t0
        result.edit.save(out / "pred" / f"{mp4.stem}.edit.json")
        report = evaluate.compare(truth, result.edit)
        if not args.quiet:
            ui.out.print(Text(f"\n{mp4.stem}\n{evaluate.format_report(report)}"), soft_wrap=True)
        rows.append({"case": mp4.stem, "video": str(mp4), "seconds": round(seconds, 3),
                     "warnings": result.warnings, "metrics": {k: _metric(report, p) for k, p in BENCH_METRICS.items()},
                     "report": report})
        del result
    mean = {}
    for key in BENCH_METRICS:
        values = [r["metrics"][key] for r in rows if r["metrics"][key] is not None]
        mean[key] = round(float(np.mean(values)), 4) if values else None

    table = Table(title=f"editast bench (n={len(rows)}, seed={args.seed})", box=box.SIMPLE_HEAD,
                  caption="cuts / effects / beats / text: F1; trans / b&w: accuracy")
    table.add_column("case", no_wrap=True)
    for key in BENCH_METRICS:
        table.add_column(key, justify="right")
    table.add_column("time", justify="right")

    def cell(v: Optional[float]) -> str:
        return "-" if v is None else f"{v:.3f}"

    for r in rows:
        table.add_row(r["case"], *(cell(r["metrics"][k]) for k in BENCH_METRICS), f"{r['seconds']:.1f}s")
    table.add_row("mean", *(cell(mean[k]) for k in BENCH_METRICS), "", style="bold")
    ui.out.print(table)
    path = _write_json(out / "bench_results.json", {"n": len(rows), "seed": args.seed, "mean": mean, "cases": rows})
    ui.out.print(Text(f"wrote {path}"))
    return 0


def _parse_clip_options(values: Optional[list[str]]) -> dict[str, Path]:
    clips: dict[str, Path] = {}
    for value in values or []:
        if "=" not in value:
            raise CliError(f"--clip expects GROUP=PATH, got {value!r}")
        group, path = value.split("=", 1)
        group = group.strip()
        if not group or not path:
            raise CliError(f"--clip expects GROUP=PATH, got {value!r}")
        if group in clips:
            raise CliError(f"--clip gives source group {group} more than once")
        clips[group] = Path(path)
    return clips


def cmd_export(args: argparse.Namespace, ui: _Ui) -> int:
    exporter = _require("editast.export", "timeline export")
    edit = _load_edit(args.file)
    src = Path(args.file)
    out = Path(args.output) if args.output else src.with_name(f"{_stem(src)}.{args.format}")
    media_dir = Path(args.media_dir) if args.media_dir else out.parent
    clips = _parse_clip_options(args.clip)
    try:
        text = exporter.export(edit, args.format, fps=args.fps, title=args.title,
                               media_dir=media_dir, beat_markers=not args.no_beats,
                               drop_frame=args.drop_frame, clips=clips or None)
    except exporter.ExportError as exc:
        raise CliError(str(exc)) from exc
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    ui.out.print(Text(f"wrote {out}"))
    for group, path in clips.items():
        if not path.expanduser().is_file():
            ui.warn(f"--clip {group}: {path} does not exist, so the clip will be offline")
    groups = sorted({exporter._group(s) for s in edit.shots()} - set(clips))
    if groups:
        ui.info(f"relink the placeholder clips to your footage: "
                f"{', '.join(g + exporter.PLACEHOLDER_EXT for g in groups)}")
    return 0


def cmd_compare(args: argparse.Namespace, ui: _Ui) -> int:
    evaluate = _require("editast.bench.evaluate", "comparing edits")
    a, b = _load_edit(args.a), _load_edit(args.b)
    if args.json:
        result = evaluate.compare(a, b) if args.truth else {"similarity": evaluate.similarity(a, b)}
        ui.out.print(Text(json.dumps(result, default=_json_default, ensure_ascii=False)))
        return 0
    if args.truth:
        ui.out.print(Text(evaluate.format_report(evaluate.compare(a, b))), soft_wrap=True)
    else:
        ui.out.print(Text(f"similarity: {evaluate.similarity(a, b):.3f}"))
    return 0


def cmd_retention(args: argparse.Namespace, ui: _Ui) -> int:
    retention = _require("editast.retention", "the retention analysis")
    edit = _load_edit(args.file)
    name = _stem(Path(args.file))
    try:
        curve = retention.read_retention(args.curve, args.duration or retention.full_duration(edit))
        report = retention.join_retention(edit, curve, name)
    except ValueError as exc:
        raise CliError(str(exc)) from exc
    table = Table(title=escape(f"{name}: {report.duration:.1f} s, seen in steps of {report.step:.2f} s"),
                  box=box.SIMPLE_HEAD)
    for col in ("section", "from", "to", "viewers", "change"):
        table.add_column(col, justify="left" if col == "section" else "right")
    for s in report.sections:
        seen = s.change is not None
        table.add_row(s.role, f"{s.start:.1f} s", f"{s.end:.1f} s",
                      f"{s.viewers_start:.0%} -> {s.viewers_end:.0%}" if seen else "the curve cannot tell",
                      f"{100 * s.change:+.0f}%" if seen else "-")
    ui.out.print(table)
    for line in retention.summary_lines(report):
        ui.out.print(Text(line), soft_wrap=True)
    for warning in report.warnings:
        ui.warn(warning)
    out = Path(args.output) if args.output else Path("out") / "retention"
    ui.out.print(Text(f"wrote {_write_json(out / f'{name}.retention.json', report.model_dump(mode='json'))}"))
    try:
        html = _require("editast.report.html", "the HTML report")
        page = html.write_report(edit, out / f"{name}.retention.html",
                                 signals=retention.report_signals(curve, report.duration))
        ui.out.print(Text(f"wrote {page}"))
    except Exception as exc:
        ui.warn(f"skipped {name}.retention.html: {_reason(exc)}")
    return 0


def cmd_schema(args: argparse.Namespace, ui: _Ui) -> int:
    text = json.dumps(Edit.json_schema(), indent=2)
    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + "\n", encoding="utf-8")
        ui.out.print(Text(f"wrote {path}"))
    else:
        sys.stdout.write(text + "\n")
    return 0


def cmd_midi(args: argparse.Namespace, ui: _Ui) -> int:
    midi = _require("editast.midi", "MIDI export")
    src = Path(args.file)
    edit = _load_edit(args.file)
    out = Path(args.output) if args.output else src.with_name(f"{_stem(src)}.mid")
    _check_output(out, [("edit", src)])
    try:
        data = midi.to_midi(edit, title=_stem(src), steady=args.steady)
    except ValueError as exc:
        raise CliError(str(exc)) from exc
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(data)
    ui.out.print(Text(f"wrote {out}"))
    ui.info("tracks: " + ", ".join(f"{name} ({len(notes)})" for name, notes in midi.midi_notes(edit).items()))
    if args.steady:
        ui.info(f"steady tempo: {midi.steady_bpm(edit):.1f} BPM from the first beat on "
                "(the file can start with another)")
    if edit.music is None or len(edit.music.beats) < 2:
        ui.warn("the edit has no beats, so the file has a steady tempo and its bars mean nothing")
    return 0


def cmd_fetch(args: argparse.Namespace, ui: _Ui) -> int:
    from editast.fetch import download, is_url

    if not is_url(args.url):
        raise CliError(f"not a URL: {args.url}")
    ui.info(f"downloading {args.url}")
    ui.out.print(Text(str(download(args.url, args.output))))
    return 0


def cmd_batch(args: argparse.Namespace, ui: _Ui) -> int:
    from editast.fetch import is_url
    from editast.pipeline import analyze, summarize_edits

    sources: list[str] = []
    for item in args.inputs:
        sources += [item] if is_url(item) else [str(p) for p in _collect_videos([item])]
    if not sources:
        raise CliError("no videos to analyse")
    out = Path(args.output)
    config = _config(args)
    printer: Optional[ModuleType] = None
    try:
        printer = importlib.import_module("editast.lang.printer")
    except Exception as exc:
        ui.warn(f"EditScript output disabled (editast.lang.printer: {type(exc).__name__}: {exc})")
    edits: list[tuple[str, Edit]] = []
    failed: list[dict[str, str]] = []
    used: set[str] = set()
    for i, src in enumerate(sources, 1):
        ui.info(f"[{i}/{len(sources)}] {src}")
        try:
            result = analyze(src, config, progress=None if args.quiet else ui.progress("analyze"))
        except Exception as exc:
            failed.append({"source": src, "error": f"{type(exc).__name__}: {exc}"})
            ui.warn(f"{src}: {type(exc).__name__}: {exc}")
            continue
        stem = base = _stem(Path(result.ctx.path))
        k = 2
        while stem in used:
            stem, k = f"{base}_{k}", k + 1
        used.add(stem)
        edit = result.edit
        edit.save(out / f"{stem}.edit.json")
        if printer is not None:
            try:
                (out / f"{stem}.edit").write_text(printer.to_dsl(edit), encoding="utf-8")
            except Exception as exc:
                ui.warn(f"{stem}.edit skipped: {type(exc).__name__}: {exc}")
        for warning in result.warnings:
            ui.warn(f"{stem}: {warning}")
        edits.append((src, edit))
        del result  # frames are large; keep only the edit
    summary = summarize_edits(edits)
    summary["failed"] = failed
    path = _write_json(out / "batch_summary.json", summary)

    table = Table(title=f"patterns across {len(edits)} video(s)", box=box.SIMPLE_HEAD)
    table.add_column("pattern")
    table.add_column("videos", justify="right")
    table.add_column("share", justify="right")
    table.add_column("meaning")
    for key, info in summary["patterns"].items():
        table.add_row(escape(key), str(info["videos"]), f"{100 * info['fraction']:.0f}%", escape(info["phrase"]))
    ui.out.print(table)
    for line in summary["common"]:
        ui.out.print(Text(f"- {line}"), soft_wrap=True)
    ui.out.print(Text(f"wrote {path}"))
    return 0 if edits else 1


def _load_cohort(inputs: Sequence[str], warnings: list[str]) -> list[tuple[str, Edit]]:
    """Named edits from files, folders and wildcards; unreadable files are skipped with a warning."""
    paths: list[str] = []
    for item in inputs:
        if Path(item).exists() or not any(c in item for c in "*?["):
            paths.append(item)
            continue
        # PowerShell and cmd hand wildcards over unexpanded. The part that exists is taken literally: "[2026] sep/*".
        parts = Path(item).parts
        known = next((i for i in range(len(parts), 0, -1) if Path(*parts[:i]).exists()), 0)
        pattern = os.path.join(glob.escape(str(Path(*parts[:known]))), *parts[known:]) if known else item
        found = sorted(f for f in glob.glob(pattern, recursive=True)
                       if Path(f).is_dir() or Path(f).suffix.lower() in (".json", ".edit"))
        if not found:
            raise CliError(f"no edit file matches {item}")
        paths += found
    files = list(dict.fromkeys(_collect_edits(paths)))
    edits = []
    for name, path in zip(_template_names(files), files):
        try:
            edits.append((name, _load_edit(str(path))))
        except (CliError, ValueError, OSError) as exc:
            warnings.append(f"skipped {path}: {str(exc).splitlines()[0]}")
    return edits


def cmd_drift(args: argparse.Namespace, ui: _Ui) -> int:
    drift = _require("editast.drift", "drift analysis")
    skipped: list[str] = []
    baseline, recent = _load_cohort(args.baseline, skipped), _load_cohort(args.recent, skipped)
    candidate = (_stem(Path(args.candidate)), _load_edit(args.candidate)) if args.candidate else None
    try:
        report = drift.compare_cohorts(baseline, recent, candidate)
    except ValueError as exc:
        raise CliError("; ".join([str(exc), *skipped])) from exc
    report.warnings[:0] = skipped

    for warning in report.warnings:  # before the numbers they are about
        ui.warn(warning)
    table = Table(title=f"format drift: {report.baseline.n} baseline vs {report.recent.n} recent video(s)",
                  box=box.SIMPLE_HEAD, caption="drift: 0 = what chance alone gives, 1 = the two sets do not overlap")
    for col in ("feature", "baseline", "recent", "change", "drift", "status"):
        table.add_column(col, justify="left" if col in ("feature", "status") else "right")
    styles = {"drifting": "yellow", "saturated": "magenta", "inconclusive": "dim"}
    for f in report.features:
        name, old, new = drift.moved(f)
        table.add_row(escape(name), old, new, drift.format_change(f), "-" if f.drift is None else f"{f.drift:.2f}",
                      f.status, style=styles.get(f.status))
    ui.out.print(table)
    for line in drift.summary_lines(report):
        ui.out.print(Text(line), soft_wrap=True)
    out = Path(args.output) if args.output else Path("out") / "drift"
    ui.out.print(Text(f"wrote {_write_json(out / 'drift.json', report.model_dump(mode='json'))}"))
    try:
        html = _require("editast.report.drift", "the HTML drift report")
        ui.out.print(Text(f"wrote {html.write_drift_report(report, out / 'drift.report.html')}"))
    except Exception as exc:
        ui.warn(f"skipped drift.report.html: {_reason(exc)}")
    return 0


# =========================================================================== parser


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="editast",
        description="Reverse-engineer viral short-form video edits into an Abstract Syntax Tree, and render new ones.",
    )
    parser.add_argument("--version", action="version", version=f"editast {__version__}")
    parser.add_argument("--debug", action="store_true", help="show tracebacks and debug logging")
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    analysis = argparse.ArgumentParser(add_help=False)
    defaults = AnalysisConfig()
    analysis.add_argument("--no-text", action="store_true", help="skip text overlay detection")
    analysis.add_argument("--no-ocr", action="store_true", help="detect text boxes without reading them")
    analysis.add_argument("--no-audio", action="store_true", help="skip music analysis")
    analysis.add_argument("--long-side", type=_positive_int, default=defaults.analysis_long_side, metavar="N",
                          help=f"analysis resolution, long side in px (default {defaults.analysis_long_side})")
    analysis.add_argument("--fps", type=_positive_float, default=None, metavar="F", help="analysis frame rate (default: source)")
    analysis.add_argument("--max-duration", type=_positive_float, default=defaults.max_duration, metavar="S",
                          help=f"analyse at most S seconds (default {defaults.max_duration:g})")
    analysis.add_argument("--quiet", "-q", action="store_true", help="only print results and warnings")

    p = sub.add_parser("analyze", parents=[analysis], help="analyse a video file or URL into an edit AST")
    p.add_argument("source", help="video file or URL")
    p.add_argument("-o", "--output", metavar="OUT_DIR", help="output folder (default ./out/<stem>)")
    p.set_defaults(func=cmd_analyze)

    p = sub.add_parser("xray", help="play a video with its edit running underneath, in sync")
    p.add_argument("edit", help="edit file (.json or .edit)")
    p.add_argument("--video", metavar="FILE", help="the video of this edit (default: the file it was analysed from)")
    p.add_argument("-o", "--output", metavar="OUT.mp4", help="output video (default ./out/<edit>.xray.mp4)")
    p.add_argument("--size", type=_parse_size, metavar="WxH", help="output size (default 1080x1920 or 1920x1080)")
    p.set_defaults(func=cmd_xray)

    p = sub.add_parser("show", help="print a saved edit (.json or .edit)")
    p.add_argument("file")
    p.add_argument("--format", "-f", choices=("tree", "dsl", "compact", "json", "summary"), default="tree")
    p.set_defaults(func=cmd_show)

    p = sub.add_parser("flashcheck", help="check a video for flashing above the photosensitivity limits")
    p.add_argument("video", help="finished video file; the exit code is 1 when it is over the limits")
    p.add_argument("--edit", metavar="FILE", help="edit of this video (.json or .edit): names the decisions that flash")
    p.add_argument("-o", "--output", metavar="OUT_DIR", help="also write <video>.flashes.json to this folder")
    p.set_defaults(func=cmd_flashcheck)

    p = sub.add_parser("render", help="render an edit template with your own clips")
    p.add_argument("template", help="edit file (.json or .edit)")
    p.add_argument("--clips", nargs="+", required=True, metavar="PATH", help="video files and/or folders")
    p.add_argument("--music", metavar="FILE", help="audio track to mux into the output")
    p.add_argument("--retime", action="store_true", help="move the edit onto the tempo grid of --music")
    p.add_argument("--fit", action="store_true",
                   help="fit the edit to --music: its tempo grid, with the edit's drop on a drop of the song")
    p.add_argument("--music-start", type=float, default=None, metavar="S",
                   help="start --music S seconds in (as printed by `editast fit`)")
    p.add_argument("-o", "--output", metavar="OUT.mp4", help="output video (default ./out/<template>.render.mp4)")
    p.add_argument("--size", type=_parse_size, metavar="WxH", help="output size, e.g. 1080x1920")
    p.add_argument("--fps", type=_positive_float, metavar="F", help="output frame rate")
    p.set_defaults(func=cmd_render)

    p = sub.add_parser("shotlist", help="list what to film to remake an edit with your own footage")
    p.add_argument("file", metavar="EDIT", help="edit file (.json or .edit)")
    p.add_argument("--video", metavar="FILE", help="the original video, for a frame of every clip on the page "
                                                   "(default: the analysed file, when it is still there)")
    p.add_argument("-o", "--output", metavar="OUT_DIR",
                   help="also write <name>.shotlist.csv (one row per shot) and <name>.shotlist.html (a page to print)")
    p.set_defaults(func=cmd_shotlist)

    p = sub.add_parser("fit", help="fit edit templates to a song and write the best fit's AST")
    p.add_argument("song", help="audio or video file with the music")
    p.add_argument("templates", nargs="+", metavar="TEMPLATE",
                   help="edit files (.edit.json / .edit) and/or folders searched for *.edit.json")
    p.add_argument("-o", "--output", metavar="OUT_DIR", help="output folder (default ./out/fit)")
    p.add_argument("--top", type=int, default=10, metavar="N", help="templates shown in the ranking (default 10)")
    p.set_defaults(func=cmd_fit)

    p = sub.add_parser("vary", help="write variants of an edit for an A/B test, each with one decision changed")
    p.add_argument("file", help="edit file (.json or .edit)")
    p.add_argument("--only", nargs="+", metavar="NAME",
                   help="only these variants: hook-short, hook-long, drop-early, hard-cuts, no-effects, no-text")
    p.add_argument("-o", "--output", metavar="OUT_DIR", help="output folder (default ./out/vary)")
    p.set_defaults(func=cmd_vary)

    p = sub.add_parser("bench", parents=[analysis], help="score the analyzers on synthetic edits with a known AST")
    p.add_argument("--n", type=int, default=5, help="number of cases (default 5)")
    p.add_argument("--seed", type=int, default=0, help="first seed (default 0)")
    p.add_argument("-o", "--output", default=str(Path("out") / "bench"), metavar="DIR",
                   help="output folder (default ./out/bench)")
    p.set_defaults(func=cmd_bench)

    p = sub.add_parser("compare", help="similarity of two edits, or a score against a truth edit")
    p.add_argument("a", metavar="A")
    p.add_argument("b", metavar="B")
    p.add_argument("--truth", action="store_true", help="treat A as the ground truth and print the full report")
    p.add_argument("--json", action="store_true", help="print the comparison result as JSON")
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("export", help="write an edit as an FCPXML, FCP 7 XML or EDL timeline (Resolve, Premiere, Final Cut)")
    p.add_argument("file", help="edit file (.json or .edit)")
    p.add_argument("--format", "-f", choices=("fcpxml", "xml", "otio", "edl"), default="fcpxml",
                   help="fcpxml: clips, dissolves and markers; otio: the same, with the same options, as "
                        "OpenTimelineIO; xml: Final Cut Pro 7 XML for Premiere Pro; "
                        "edl: CMX 3600, cuts only (default fcpxml)")
    p.add_argument("-o", "--output", metavar="FILE", help="output file (default next to FILE)")
    p.add_argument("--fps", type=_positive_float, metavar="F", help="timeline frame rate (default: the source's)")
    p.add_argument("--drop-frame", action="store_true", help="EDL: use drop-frame timecode at 29.97 or 59.94 fps")
    p.add_argument("--title", help="timeline name (default: the source's name)")
    p.add_argument("--media-dir", metavar="DIR",
                   help="FCPXML and XML: folder the placeholder clips point to (default: the output's folder)")
    p.add_argument("--no-beats", action="store_true", help="FCPXML and XML: no markers on beats")
    p.add_argument("--clip", action="append", metavar="GROUP=PATH",
                   help="use PATH instead of the placeholder for source group GROUP (repeatable)")
    p.set_defaults(func=cmd_export)

    p = sub.add_parser("retention", help="find the edit decisions where viewers leave, from a retention export")
    p.add_argument("file", metavar="FILE", help=".edit.json or .edit file of the video")
    p.add_argument("curve", metavar="CURVE",
                   help="its audience retention: YouTube Studio's .zip or .csv export, an Analytics API result "
                        "(.json / .csv), or a .csv with the columns time (seconds) and retention")
    p.add_argument("--duration", type=_positive_float, metavar="S",
                   help="length of the whole video, if the edit covers only its start")
    p.add_argument("-o", "--output", metavar="OUT_DIR", help="output folder (default ./out/retention)")
    p.set_defaults(func=cmd_retention)

    p = sub.add_parser("schema", help="print the Edit JSON schema")
    p.add_argument("-o", "--output", metavar="FILE")
    p.set_defaults(func=cmd_schema)

    p = sub.add_parser("midi", help="write an edit as MIDI: tempo, bars, sections and a note per decision")
    p.add_argument("file", help="edit file (.json or .edit)")
    p.add_argument("-o", "--output", metavar="FILE", help="output file (default next to FILE)")
    p.add_argument("--steady", action="store_true",
                   help="one steady tempo from the first beat on, the one that fits the beats best, "
                        "instead of following every beat")
    p.set_defaults(func=cmd_midi)

    p = sub.add_parser("fetch", help="download a video from a URL (needs yt-dlp)")
    p.add_argument("url")
    p.add_argument("-o", "--output", default=".", metavar="DIR", help="download folder (default .)")
    p.set_defaults(func=cmd_fetch)

    p = sub.add_parser("batch", parents=[analysis], help="analyse many videos and summarise their common patterns")
    p.add_argument("inputs", nargs="+", metavar="INPUT", help="video files, folders or URLs")
    p.add_argument("-o", "--output", required=True, metavar="DIR")
    p.set_defaults(func=cmd_batch)

    p = sub.add_parser("drift", help="find which editing habits shifted between two sets of edits")
    p.add_argument("--baseline", nargs="+", required=True, metavar="PATH",
                   help="the older edits: files (.edit.json / .edit), folders searched for *.edit.json, or wildcards")
    p.add_argument("--recent", nargs="+", required=True, metavar="PATH", help="the newer edits, given the same way")
    p.add_argument("--candidate", metavar="FILE", help="also score how novel this edit is among the recent ones")
    p.add_argument("-o", "--output", metavar="OUT_DIR", help="output folder (default ./out/drift)")
    p.set_defaults(func=cmd_drift)
    return parser


def _configure_streams() -> None:
    """Never crash on characters the console encoding cannot show (OCR text, emoji).

    Redirected output (files, pipes) is written as UTF-8: on Windows it would
    otherwise use the legacy code page, which has no arrows or multiplication sign.
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            if stream.isatty():
                reconfigure(errors="replace")
            else:
                reconfigure(encoding="utf-8", errors="replace")
        except (ValueError, OSError):
            pass


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Entry point of the ``editast`` command; returns the process exit code."""
    args = build_parser().parse_args(argv)
    _configure_streams()
    if args.debug:
        logging.basicConfig(level=logging.DEBUG, format="%(levelname)s %(name)s: %(message)s")
    ui = _Ui(quiet=getattr(args, "quiet", False))
    try:
        return int(args.func(args, ui) or 0)
    except KeyboardInterrupt:
        ui.err.print("interrupted")
        return 130
    except CliError as exc:
        ui.err.print(Text.assemble(("error: ", "bold red"), str(exc)))
        return 1
    except Exception as exc:
        if args.debug:
            raise
        ui.err.print(Text.assemble(("error: ", "bold red"), f"{type(exc).__name__}: {exc}"))
        ui.err.print(Text("(run with --debug for the traceback)", style="dim"))
        return 1
