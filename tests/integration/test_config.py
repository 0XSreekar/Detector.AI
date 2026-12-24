import copy

import pytest

from capqc.config import ConfigError, check, load_config


def test_real_config_loads():
    cfg = load_config()
    assert cfg["ratings"] == ["2.00", "2.25", "2.50", "3.15", "4.00"]
    assert cfg["box"]["quantity"] == 50
    assert cfg["lids"]["model"].startswith("/")


@pytest.mark.parametrize("section,key,value", [
    ("box", "rows", 9), ("lids", "agree", 2), ("lids", "agree", 6),
    ("sticker", "min_confidence", 1.5), ("web", "port", "8000"),
])
def test_bad_values_are_refused(section, key, value):
    cfg = copy.deepcopy(load_config())
    cfg[section][key] = value
    with pytest.raises(ConfigError):
        check(cfg)


def test_unquoted_rating_is_refused():
    cfg = load_config()
    cfg["ratings"] = [2.50]
    with pytest.raises(ConfigError):
        check(cfg)
