"""The reference pages under docs/reference/ list exactly the knobs the code has."""

from __future__ import annotations

import dataclasses
import pathlib
import re

from simpleloop.config.server_args import ServerArgs
from simpleloop.managers.io_struct import SamplingParams

ROOT = pathlib.Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "docs" / "reference"
ENV_VAR = re.compile(r"SIMPLELOOP_[A-Z0-9_]+")


def _table_keys(page: str) -> set[str]:
    """First-column names of the page's tables: rows that start with | `name` |."""
    text = (REFERENCE / page).read_text(encoding="utf-8")
    return set(re.findall(r"^\| `([A-Za-z_][A-Za-z0-9_]*)` \|", text, re.M))


def test_server_args_page_matches_dataclass():
    from simpleloop.entrypoints.http_server import HttpArgs

    fields = {f.name for f in dataclasses.fields(ServerArgs)} | {f.name for f in dataclasses.fields(HttpArgs)}
    assert _table_keys("server_args.md") == fields  # the engine's arguments and the HTTP launcher's own


def test_sampling_params_page_matches_dataclass():
    assert _table_keys("sampling_params.md") == {f.name for f in dataclasses.fields(SamplingParams)}


def test_environment_variables_page_matches_code():
    used, engine = set(), ""
    for folder in ("simpleloop", "tests", "scripts"):
        for path in (ROOT / folder).rglob("*.py"):
            text = path.read_text(encoding="utf-8")
            used |= set(ENV_VAR.findall(text))
            engine += text if folder == "simpleloop" else ""
    keys = _table_keys("environment_variables.md")
    assert {k for k in keys if ENV_VAR.fullmatch(k)} == used
    others = {k for k in keys if not ENV_VAR.fullmatch(k)}  # other libraries' variables the engine sets
    assert {k for k in others if f'"{k}"' not in engine} == set()


def test_settings_registry_is_documented():
    """Every machine-dependent setting of the registry (config/settings.py) has a row in the design page."""
    from simpleloop.config.settings import REGISTRY

    page = ROOT / "docs" / "design" / "autotuning.md"
    text = page.read_text(encoding="utf-8")
    rows = set(re.findall(r"^\| `([A-Za-z_][A-Za-z0-9_]*)` \|", text, re.M))
    assert {s.name for s in REGISTRY} <= rows, {s.name for s in REGISTRY} - rows
