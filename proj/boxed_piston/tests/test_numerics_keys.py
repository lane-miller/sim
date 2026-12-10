"""Unknown numerics config keys warn instead of silently dropping (design.md section 12)."""

import warnings
from pathlib import Path

import pytest

from boxrad.config import Config, _numerics_from_dict

CONFIGS_DIR = Path(__file__).resolve().parents[1] / "configs"


def test_unknown_key_warns_with_name():
    with pytest.warns(UserWarning, match="foo_bar"):
        _numerics_from_dict({"foo_bar": 1})


@pytest.mark.parametrize("key", ["boundary", "max_thin_cells", "small_cell"])
def test_backlog_keys_warn(key):
    with pytest.warns(UserWarning, match=key):
        _numerics_from_dict({key: 1})


def test_known_keys_only_no_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _numerics_from_dict({"ppw": 10.0, "cfl_safety": 0.5})


CONFIG_PATHS = sorted(CONFIGS_DIR.rglob("*.json"))


@pytest.mark.parametrize("path", CONFIG_PATHS, ids=str)
def test_configs_parse_without_warning(path):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        Config.from_file(path)
