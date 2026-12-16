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


def test_default_expert_rules_support_both_classes():
    cfg = load_config()
    assert {r.conclusion for r in cfg.expert.rules} == {0, 1}
    assert cfg.expert.facts


def test_rule_with_unknown_fact_raises(tmp_path):
    (tmp_path / "configs").mkdir()
    text = DEFAULT_CONFIG.read_text().replace(
        'if = ["DER_mass_vis:HIGH"]', 'if = ["DER_mass_vis:NOPE"]'
    )
    path = tmp_path / "configs" / "bad.toml"
    path.write_text(text)
    with pytest.raises(ValueError, match="unknown facts"):
        load_config(path)


def test_default_config_experiments_section():
    cfg = load_config()
    e = cfg.experiments
    assert e.seed_std == pytest.approx(0.0027)
    names = [n for n, _ in e.expert_variants]
    assert names == ["R1-R4+R5", "R1-R4+R5+R6"]
    for _, variant in e.expert_variants:
        assert variant.rules[:4] == cfg.expert.rules  # R1 to R4 unchanged (D35)
    assert e.attribution_seeds == (0, 1, 2, 3, 4)
    assert e.forward_seeds == (0, 1, 2)
    assert e.forward_steps == 5
    assert [n for n, _ in e.feature_groups] == [
        "mass",
        "momentum",
        "angles",
        "directions",
        "jets",
        "vbf",
    ]
    assert e.e9_feature == "DER_pt_h"
    assert [n for n, _ in e.e9_variants] == ["R1-R4+R7+R8", "R1-R4+R9+R10"]
    assert e.bayes_nn_sizes == (12000, 48000)
    assert e.bayes_knn_k == (50, 100, 200, 400, 800)
