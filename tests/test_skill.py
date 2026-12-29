"""The Agent Skill in skills/editast: valid metadata, and only commands and code that work."""

from __future__ import annotations

import re
import shlex
from pathlib import Path

import pytest

from editast.cli import build_parser

ROOT = Path(__file__).parent.parent
SKILL = ROOT / "skills" / "editast" / "SKILL.md"
TEXT = SKILL.read_text(encoding="utf-8")
EXAMPLE = next((ROOT / "examples" / "youtube-car-edits").glob("*.edit.json"))


def commands() -> list[str]:
    """Every ``editast ...`` command in the skill's code blocks and inline code."""
    code = re.findall(r"`([^`\n]+)`", re.sub(r"```.*?```", "", TEXT, flags=re.S))
    for block in re.findall(r"```bash\n(.*?)```", TEXT, flags=re.S):
        code += block.splitlines()
    found = [re.split(r"\s+(?:#|\|\|)", line)[0].strip() for line in code]
    return sorted({c for c in found if c.startswith("editast ")})


def test_metadata_follows_the_agent_skills_specification():
    """https://agentskills.io/specification"""
    head = re.match(r"---\n(.*?)\n---\n", TEXT, flags=re.S)
    assert head
    meta = dict(line.split(": ", 1) for line in head[1].splitlines())
    assert set(meta) <= {"name", "description", "license", "compatibility", "metadata", "allowed-tools"}
    assert meta["name"] == SKILL.parent.name and len(meta["name"]) <= 64
    assert re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", meta["name"])
    assert 0 < len(meta["description"]) <= 1024 and len(meta["compatibility"]) <= 500
    for value in meta.values():  # plain YAML text: these would end it or start something else
        assert ": " not in value and " #" not in value and value[0] not in "\"'[{>|*&!%@`"
    assert TEXT.count("\n") < 500


def test_there_are_commands_to_check():
    assert {"analyze", "show", "render", "fit", "batch", "compare", "export"} <= {c.split()[1] for c in commands()}


@pytest.mark.parametrize("command", commands())
def test_commands_exist_with_these_options(command):
    args = shlex.split(command)[1:]
    if args[-1:] in (["--help"], ["--version"]):
        args = [args[-1]]
    try:
        build_parser().parse_args(args)
    except SystemExit as exc:  # --help and --version print and exit with 0; a wrong option exits with 2
        assert exc.code == 0, command


def test_python_example_runs(capsys):
    (code,) = re.findall(r"```python\n(.*?)```", TEXT, flags=re.S)
    path = "out/clip/clip.edit.json"
    assert path in code
    exec(code.replace(path, EXAMPLE.as_posix()), {})  # noqa: S102 - our own documentation
    assert "s1 0.0 " in capsys.readouterr().out


def test_readme_points_to_the_skill():
    assert "skills/editast" in (ROOT / "README.md").read_text(encoding="utf-8")
