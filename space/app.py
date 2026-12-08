"""Hugging Face Space: reverse-engineer a video edit in the browser.

Upload a short video (or paste a link) and get the Edit AST, EditScript and the
interactive HTML timeline report from https://github.com/Pranav-Conova/video-reverse-engineer
"""
from __future__ import annotations

import html
import json
import shutil
import tempfile
import time
from pathlib import Path

import gradio as gr

try:  # ZeroGPU Spaces need at least one @spaces.GPU function at startup.
    import spaces

    @spaces.GPU(duration=10)
    def _zerogpu_probe() -> None:
        """Never called: the analysis runs on CPU, so it costs no GPU quota."""
except ImportError:  # plain CPU Space or local run
    pass

from editast.context import AnalysisConfig
from editast.lang.printer import to_dsl
from editast.pipeline import analyze, signals_for_report
from editast.report.html import write_report
from editast.report.tree import summary_text

MAX_SECONDS = 90.0  # keep the free CPU Space responsive
REPO = "https://github.com/Pranav-Conova/video-reverse-engineer"


def run(video: str | None, url: str, use_ocr: bool, progress=gr.Progress()):
    source = (url or "").strip() or video
    if not source:
        raise gr.Error("Upload a video or paste a link first.")
    out = Path(tempfile.mkdtemp(prefix="editast_"))
    if not (url or "").strip():  # analyse a copy with a short name, so reports don't show temp paths
        clean = out / "upload" / Path(video).name
        clean.parent.mkdir()
        shutil.copy(video, clean)
        source = str(clean)
    progress(0.05, desc="Analysing (about 30 s for a 30 s clip)…")
    t0 = time.time()
    config = AnalysisConfig(max_duration=MAX_SECONDS, ocr=use_ocr)
    try:
        result = analyze(source, config)
    except Exception as exc:  # show a readable message instead of a stack trace
        raise gr.Error(f"Analysis failed: {type(exc).__name__}: {exc}") from exc
    edit = result.edit

    stem = Path(str(result.ctx.path)).stem or "edit"
    json_path = edit.save(out / f"{stem}.edit.json")
    dsl = to_dsl(edit)
    dsl_path = out / f"{stem}.edit"
    dsl_path.write_text(dsl, encoding="utf-8")
    report_path = Path(write_report(edit, out / f"{stem}.report.html", ctx=result.ctx,
                                    signals=signals_for_report(result)))

    report_html = report_path.read_text(encoding="utf-8")
    frame = (f'<iframe srcdoc="{html.escape(report_html, quote=True)}" '
             'style="width:100%;height:720px;border:0;border-radius:8px;background:white"></iframe>')
    summary = summary_text(edit).replace(str(out / "upload") + "/", "")
    if result.warnings:
        summary += "\n\nWarnings:\n" + "\n".join(f"- {w}" for w in result.warnings)
    summary += f"\n\nAnalysed in {time.time() - t0:.1f} s (first {MAX_SECONDS:.0f} s of the video)."
    return summary, frame, dsl, [str(json_path), str(dsl_path), str(report_path)]


with gr.Blocks(title="Video Reverse Engineer") as demo:
    gr.Markdown(
        f"""# 🎬 Video Reverse Engineer
Drop in a TikTok, Reel, Short or trailer. Get back every cut, beat, zoom, transition and caption as an **Edit AST**,
plus the rules the edit follows (*"cuts every beat after the drop"*).

Open source and runs fully offline on CPU: [GitHub]({REPO}) · `pip install "editast[ocr,fetch]"` · ⭐ the repo if it helps!"""
    )
    with gr.Row():
        with gr.Column(scale=1):
            video = gr.Video(label="Upload a video (first 90 s are analysed)", sources=["upload"], height=360)
            url = gr.Textbox(label="…or paste a video link",
                             placeholder="https://www.youtube.com/shorts/...",
                             info="Some sites block downloads from cloud servers; uploading always works.")
            use_ocr = gr.Checkbox(value=True, label="Read captions and on-screen text (OCR, slower)")
            go = gr.Button("Reverse-engineer the edit", variant="primary")
        with gr.Column(scale=1):
            summary = gr.Textbox(label="Summary", lines=14)
            files = gr.File(label="Downloads: Edit AST (.edit.json), EditScript (.edit), HTML report")
    report = gr.HTML(label="Interactive timeline report")
    dsl = gr.Code(label="EditScript", language=None, lines=20)
    gr.Markdown(
        f"Re-create the edit with your own footage and music locally: "
        f"`editast render <clip>.edit.json --clips my_footage/ --music my_song.mp3 --fit -o mine.mp4`. "
        f"Found a wrong detection? [Report it]({REPO}/issues/new/choose) — every report becomes a test case. "
        "Please respect creators' rights when analysing videos."
    )
    go.click(run, [video, url, use_ocr], [summary, report, dsl, files], concurrency_limit=1)

if __name__ == "__main__":
    demo.queue(max_size=16).launch()
