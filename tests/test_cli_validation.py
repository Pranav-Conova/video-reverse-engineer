"""Reject invalid media options before dispatching a CLI command."""

import pytest

from editast import cli
from editast.context import AnalysisConfig


COMMANDS = [
    ["analyze", "input.mp4"],
    ["batch", "input.mp4", "-o", "out"],
    ["bench"],
    ["render", "template.json", "--clips", "input.mp4"],
    ["export", "template.json"],
]
ANALYSIS_OPTIONS = [(args, flag) for args in COMMANDS[:3] for flag in ("--long-side", "--max-duration")]
FPS_OPTIONS = [(args, "--fps") for args in COMMANDS]


@pytest.mark.parametrize("args,flag", ANALYSIS_OPTIONS + FPS_OPTIONS)
@pytest.mark.parametrize("value", ["0", "-10", "nan", "inf", "-inf", "1e999", "oops"])
def test_invalid_media_options_fail_before_dispatch(args, flag, value, capsys, monkeypatch):
    def unexpected_dispatch(*_):
        pytest.fail("invalid options must not reach a command handler")

    for command in ("analyze", "batch", "bench", "render", "export"):
        monkeypatch.setattr(cli, f"cmd_{command}", unexpected_dispatch)

    with pytest.raises(SystemExit) as exc:
        cli.main([*args, f"{flag}={value}"])

    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert f"argument {flag}:" in err
    assert "Traceback" not in err
    if value in ("0", "-10"):
        assert "positive" in err


@pytest.mark.parametrize("args", COMMANDS[:3])
def test_long_side_requires_an_integer(args, capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main([*args, "--long-side=1.5"])
    assert exc.value.code == 2
    assert "argument --long-side:" in capsys.readouterr().err


@pytest.mark.parametrize("args", COMMANDS[:3])
def test_valid_analysis_options_and_defaults(args):
    parser = cli.build_parser()
    defaults = parser.parse_args(args)
    config = AnalysisConfig()
    assert defaults.long_side == config.analysis_long_side
    assert defaults.fps is None
    assert defaults.max_duration == config.max_duration

    supplied = parser.parse_args([*args, "--long-side=1", "--fps=29.97", "--max-duration=0.25"])
    assert supplied.long_side == 1
    assert isinstance(supplied.long_side, int)
    assert supplied.fps == 29.97
    assert supplied.max_duration == 0.25


@pytest.mark.parametrize("args", COMMANDS[3:])
def test_valid_output_fps_and_default(args):
    parser = cli.build_parser()
    assert parser.parse_args(args).fps is None
    assert parser.parse_args([*args, "--fps=23.976"]).fps == 23.976
