import pytest

from atlas_hybrid.config import DEFAULT_CONFIG, SplitConfig, load_config


def test_default_config_invariants():
    cfg = load_config()
    assert not set(cfg.data.features) & set(cfg.data.excluded)
    assert cfg.split.train + cfg.split.val + cfg.split.test == pytest.approx(1.0)
    assert cfg.data.raw_path.is_absolute()
    assert cfg.data.processed_path.is_absolute()


def test_feature_also_excluded_raises(tmp_path):
    (tmp_path / "configs").mkdir()
    text = DEFAULT_CONFIG.read_text().replace(
        'excluded = ["EventId"', 'excluded = ["PRI_met", "EventId"'
    )
    path = tmp_path / "configs" / "bad.toml"
    path.write_text(text)
    with pytest.raises(ValueError, match="PRI_met"):
        load_config(path)


def test_split_must_sum_to_one():
    with pytest.raises(ValueError):
        SplitConfig(0.6, 0.3, 0.3)
