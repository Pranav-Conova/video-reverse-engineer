# Contributing to Video Reverse Engineer

Thanks for helping! This project turns finished video edits into an Edit AST, and every improvement to what it can see makes it more useful to editors, researchers and developers.

You don't need to be a computer-vision expert. Some of the most useful contributions are:

- **Reporting a wrong detection** on a real video (use the "Wrong detection" issue template). Each one becomes a test case.
- **Adding an example dataset**: analyse 5–10 edits from a niche (anime, gaming, fitness, travel …) and write up what they have in common, like [`examples/youtube-car-edits`](examples/youtube-car-edits).
- **Docs and install fixes** for your OS.
- **New analyzers or better accuracy** on an existing one.

New here? The pinned [start-here issue](https://github.com/Pranav-Conova/video-reverse-engineer/issues/25) sorts open tasks from no-code to bigger. Or look for issues labelled [`good first issue`](https://github.com/Pranav-Conova/video-reverse-engineer/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22) or [`help wanted`](https://github.com/Pranav-Conova/video-reverse-engineer/issues?q=is%3Aissue+is%3Aopen+label%3A%22help+wanted%22). Comment on an issue before you start so nobody duplicates work.

## Set up

Python 3.10–3.12.

```bash
git clone https://github.com/<you>/video-reverse-engineer.git
cd video-reverse-engineer
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -e ".[ocr,fetch,dev]"
```

## Run the tests

```bash
python -m pytest                                  # full suite
python -m pytest tests/test_shots.py              # one area
EDITAST_REAL_TESTS=1 python -m pytest -k sintel   # also score the real Sintel trailer (~4 MB download)
```

The suite is CPU-heavy. `pip install pytest-xdist` and add `-n auto` to run it in parallel (one test needs ~6 GB of RAM).

## Where things live

| Path | What |
|---|---|
| `editast/analyzers/` | One module per signal: `shots`, `motion`, `timefx`, `look`, `text`, `audio` |
| `editast/build.py` | Sections, beat alignment, pattern inference, stats |
| `editast/ast/nodes.py` | The Edit AST (Pydantic models) |
| `editast/lang/` | EditScript, the text form of the AST |
| `skills/editast/` | The Agent Skill: how an AI agent should use the CLI |
| `editast/render/` | Re-rendering an AST with new clips and music |
| `editast/fit.py` | Fitting an edit to a new song |
| `editast/drift.py` | Format drift and saturation between two sets of edits |
| `editast/bench/` | Synthetic benchmark with known ground truth |
| `editast/report/` | The HTML timeline report |
| `editast/retention.py` | Joining an audience-retention curve to an edit |

[PLAN.md](PLAN.md) has the architecture and the contract each module must follow.

## Changing an analyzer

Accuracy changes must be measured. Run the benchmark before and after, and paste both in your pull request:

```bash
editast bench --n 5
```

If you fix a miss on a real video, add a small synthetic test that reproduces it (see `editast/testing/` and the existing tests for helpers).

## Pull requests

- Keep each PR to one change.
- Add or update tests.
- Make sure `python -m pytest` passes; CI runs it on Python 3.10–3.12.
- Don't commit copyrighted videos. Example folders contain only Edit ASTs and write-ups.

## Questions

Open a [Discussion](https://github.com/Pranav-Conova/video-reverse-engineer/discussions) for questions, ideas and edits you've analysed.

By contributing you agree to follow our [Code of Conduct](CODE_OF_CONDUCT.md) and that your contribution is licensed under the MIT License.
